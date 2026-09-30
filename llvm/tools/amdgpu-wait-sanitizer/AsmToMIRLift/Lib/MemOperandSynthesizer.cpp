//===- MemOperandSynthesizer.cpp - Synthesize MachineMemOperands ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MemOperandSynthesizer.h"
#include "AsmToMIRLift.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include "llvm/Support/AtomicOrdering.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

static cl::opt<bool> ForceNoAlias(
    "asm-to-mir-lift-force-no-alias",
    cl::desc("Force-disable aliasing even if they do alias in practice."),
    cl::init(false), cl::cat(getAsmToMIRLiftCategory()));

/// Returns the address space for a memory instruction based purely on its
/// opcode class. Returns -1 if the address space cannot be determined.
static int getAddressSpaceFromOpcode(const MachineInstr &MI,
                                     const SIInstrInfo &TII) {
  if (TII.isDS(MI))
    return AMDGPUAS::LOCAL_ADDRESS;
  if (SIInstrInfo::isFLATGlobal(MI))
    return AMDGPUAS::GLOBAL_ADDRESS;
  if (SIInstrInfo::isFLATScratch(MI))
    return AMDGPUAS::PRIVATE_ADDRESS;
  // Plain FLAT can address global or local memory. Use FLAT_ADDRESS so the
  // legalizer sees a valid non-atomic, non-volatile MMO and avoids the
  // conservative system-scope SeqCst default it applies when no MMO is present.
  if (TII.isFLAT(MI))
    return AMDGPUAS::FLAT_ADDRESS;
  if (SIInstrInfo::isMUBUF(MI) || SIInstrInfo::isMTBUF(MI))
    return AMDGPUAS::GLOBAL_ADDRESS;
  // All image instructions (samples, loads, stores, atomics) access global
  // memory. Image atomics are hardware-ordered via GLC — no legalizer fences.
  if (SIInstrInfo::isImage(MI))
    return AMDGPUAS::GLOBAL_ADDRESS;
  // SMEM (scalar memory) loads access constant/kernarg memory (addrspace 4).
  // Without an MMO the legalizer uses system-scope SeqCst as a conservative
  // default, causing over-conservative ordering that changes lgkmcnt placement.
  if (TII.isSMRD(MI))
    return AMDGPUAS::CONSTANT_ADDRESS;
  return -1;
}

bool MemOperandSynthesizer::run(MachineFunction &MF) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  const SIInstrInfo &TII = *ST.getInstrInfo();
  bool Modified = false;

  Module *M = MF.getFunction().getParent();
  LLVMContext &Ctx = M->getContext();

  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      // Only process memory instructions that have no MachineMemOperands.
      if (!MI.mayLoadOrStore() || !MI.memoperands().empty())
        continue;

      int AS = getAddressSpaceFromOpcode(MI, TII);
      if (AS == -1)
        continue;

      // Extract base register(s), byte offset, and access width from operands.
      // Image instructions may fail this (e.g. image_sample has vdst not vdata),
      // but we still synthesize a minimal MMO for them using unknown size.
      SmallVector<const MachineOperand *, 2> BaseOps;
      int64_t Offset = 0;
      bool OffsetIsScalable = false;
      LocationSize Width = LocationSize::beforeOrAfterPointer();
      bool GotWidth = TII.getMemOperandsWithOffsetWidth(
          MI, BaseOps, Offset, OffsetIsScalable, Width);
      // DS read2/write2 instructions with non-consecutive offsets return false
      // from getMemOperandsWithOffsetWidth, but we can still synthesize an MMO
      // with unknown size so SIInsertWaitcnts has proper memory type info.
      if (!GotWidth && !SIInstrInfo::isImage(MI) && !TII.isDS(MI))
        continue;

      // Build the synthetic MachineMemOperand.
      MachineMemOperand::Flags Flags =
          MI.mayLoad() ? MachineMemOperand::MOLoad : MachineMemOperand::MONone;
      if (MI.mayStore())
        Flags |= MachineMemOperand::MOStore;

      // SMEM accesses constant/kernarg memory (addrspace 4) which is read-only.
      // MOInvariant prevents SIInsertWaitcnts from adding these loads to
      // SLoadAddresses for WAR hazard tracking. Without it, anonymous null-ptr
      // MMOs cause false alias matches between SMEM loads and VMEM stores,
      // inserting spurious lgkmcnt waits before unrelated stores.
      if (TII.isSMRD(MI) && MI.mayLoad() && !MI.mayStore())
        Flags |= MachineMemOperand::MOInvariant;

      // GLC=1 marks a volatile access, so we set MOVolatile for those.
      // Plain FLAT (isFLAT but not isFLATGlobal) is excluded because on GFX8
      // with +flat-for-global the backend sets GLC=1 on all flat global loads
      // as a cache policy rather than to indicate volatile semantics.
      if (SIInstrInfo::isMUBUF(MI) || SIInstrInfo::isMTBUF(MI) ||
          SIInstrInfo::isFLATGlobal(MI) ||
          SIInstrInfo::isImage(MI))
        if (const MachineOperand *CPolOp =
                TII.getNamedOperand(MI, AMDGPU::OpName::cpol))
          if (CPolOp->getImm() & AMDGPU::CPol::GLC)
            Flags |= MachineMemOperand::MOVolatile;

      // SLC=1 on MUBUF/MTBUF indicates nontemporal semantics (from IR's
      // !nontemporal metadata). SIMemoryLegalizer inserts s_waitcnt expcnt(0)
      // after nontemporal VMEM loads; without MONonTemporal it uses the volatile
      // path instead and the expcnt fence is missing.
      if (SIInstrInfo::isMUBUF(MI) || SIInstrInfo::isMTBUF(MI))
        if (const MachineOperand *CPolOp =
                TII.getNamedOperand(MI, AMDGPU::OpName::cpol))
          if (CPolOp->getImm() & AMDGPU::CPol::SLC)
            Flags |= MachineMemOperand::MONonTemporal;

      // For scratch instructions, GLC or DLC indicates a volatile access.
      // GLC is set for volatile loads (both on GFX9 and GFX11).
      // DLC is set for volatile stores on GFX11 (MALL NOALLOC cache policy).
      if (SIInstrInfo::isFLATScratch(MI))
        if (const MachineOperand *CPolOp =
                TII.getNamedOperand(MI, AMDGPU::OpName::cpol))
          if (CPolOp->getImm() & (AMDGPU::CPol::GLC | AMDGPU::CPol::DLC))
            Flags |= MachineMemOperand::MOVolatile;


      // seq_cst + system scope for atomic RMW/cmpxchg (mayLoad && mayStore).
      // The legalizer clamps the scope per address space (DS→workgroup,
      // FLATScratch→singlethread, FLATGlobal→system), so system is safe to
      // pass unconditionally. MUBUF atomics are excluded: seq_cst causes the
      // legalizer to insert vmcnt fences that shift waits to wrong positions;
      // they rely on GLC+volatile + SIInsertWaitcnts tracking instead.
      SyncScope::ID SSID = SyncScope::SingleThread;
      AtomicOrdering Ordering = AtomicOrdering::NotAtomic;
      bool IsAtomicRMW = MI.mayLoad() && MI.mayStore() &&
                         (SIInstrInfo::isAtomicRet(MI) ||
                          SIInstrInfo::isAtomicNoRet(MI));
      // FP atomics (fmin, fmax, fadd) use volatile semantics in AMDGPU IR
      // rather than ordering semantics — exclude from seq_cst and mark volatile.
      if (IsAtomicRMW && SIInstrInfo::isFPAtomic(MI)) {
        Flags |= MachineMemOperand::MOVolatile;
      } else if (IsAtomicRMW && !SIInstrInfo::isMUBUF(MI) &&
                 !SIInstrInfo::isMTBUF(MI) && !SIInstrInfo::isImage(MI)) {
        SSID = SyncScope::System;
        Ordering = AtomicOrdering::SequentiallyConsistent;
      }
      // Volatile scratch operations (GLC/DLC set): MOVolatile alone is
      // sufficient. SIMemoryLegalizer's enableVolatileAndOrNonTemporal path
      // processes volatile non-atomic scratch accesses and inserts the
      // required S_WAITCNT_VSCNT_soft fence after volatile stores.
      // No explicit ordering needed — NotAtomic + MOVolatile triggers the
      // correct legalizer path.

      uint64_t Size = Width.hasValue() ? Width.getValue().getFixedValue()
                                       : MemoryLocation::UnknownSize;

      // When ForceNoAlias is enabled, assign a unique GlobalVariable
      // per instruction so BasicAA considers every pair of accesses as
      // NoAlias. This prevents SIMemoryLegalizer from inserting unnecessary
      // ordering fences between unrelated memory operations.
      MachinePointerInfo MPI;
      if (ForceNoAlias) {
        auto *Ty = Type::getInt8Ty(Ctx);
        auto *GV = new GlobalVariable(*M, Ty, /*isConst=*/false,
                                      GlobalValue::PrivateLinkage,
                                      UndefValue::get(Ty), "",
                                      nullptr, GlobalValue::NotThreadLocal, AS);
        MPI = MachinePointerInfo(GV, Offset);
      } else {
        MPI = MachinePointerInfo(static_cast<unsigned>(AS), Offset);
      }

      MachineMemOperand *MMO =
          MF.getMachineMemOperand(MPI, Flags, Size, Align(4), {},
                                  SSID, Ordering);
      MI.addMemOperand(MF, MMO);
      Modified = true;
    }
  }

  return Modified;
}
