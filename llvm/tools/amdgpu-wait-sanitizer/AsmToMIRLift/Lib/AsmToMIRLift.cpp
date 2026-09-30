//===- AsmToMIRLift.cpp - Lift asm to MIR ---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AsmToMIRLift.h"
#include "MCTargetDesc/AMDGPUTargetStreamer.h"
#include "MemOperandSynthesizer.h"
#include "SIInstrInfo.h"
#include "SIMachineFunctionInfo.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCInstPrinter.h"
#include "llvm/MC/MCInstrDesc.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"

using namespace llvm;

static cl::OptionCategory AsmToMIRLiftCategory("amdgpu-asm-to-mir-lift options");

cl::OptionCategory &llvm::getAsmToMIRLiftCategory() {
  return AsmToMIRLiftCategory;
}

static cl::opt<bool> EmitMissingReturns(
    "emit-missing-returns",
    cl::desc("Synthesize SI_RETURN_TO_EPILOG at the end of shader entry "
             "functions (VS, PS, GS, etc.) that have no explicit return "
             "instruction in the assembly. This allows SIInsertWaitcnts to "
             "insert the required final wait before the implicit shader exit."),
    cl::init(true), cl::cat(AsmToMIRLiftCategory));

static cl::opt<bool> ConnectIndirectBranchesToUnconnectedMBBs(
    "asm-to-mir-lift-connect-indirect-br",
    cl::desc("Connect indirect branches to unconnected MBBs."), cl::init(true),
    cl::cat(AsmToMIRLiftCategory));

static cl::opt<bool>
    SynthesizeMemOps("asm-to-mir-lift-synthesize-mem-ops",
                     cl::desc("Synthesize memops to help with aliasing."),
                     cl::init(true), cl::cat(AsmToMIRLiftCategory));

static cl::list<std::string>
    MIRPasses("asm-to-mir-lift-mir-passes",
              cl::desc("Run these passes for testing."), cl::CommaSeparated,
              cl::cat(AsmToMIRLiftCategory));

/// Info about a ;;#ASMSTART / ;;#ASMEND block extracted by pre-scan.
struct InlineAsmBlock {
  unsigned AsmStartLine;
  unsigned AsmEndLine;
  std::string Comment;
};

AsmToMIRLift::~AsmToMIRLift() = default;

StringRef AsmToMIRLift::getCPU() const { return STI->getCPU(); }

namespace {

/// Subclass of AMDGPUTargetStreamer that intercepts .amdhsa_kernel directives
/// to record which function names are HSA kernels (entry functions).
class AsmToMIRLiftTargetStreamer : public AMDGPUTargetStreamer {
  DenseSet<StringRef> &KernelNames;

public:
  AsmToMIRLiftTargetStreamer(MCStreamer &S, DenseSet<StringRef> &KernelNames)
      : AMDGPUTargetStreamer(S), KernelNames(KernelNames) {}

  void EmitAmdhsaKernelDescriptor(
      const MCSubtargetInfo &STI, StringRef KernelName,
      const AMDGPU::MCKernelDescriptor &KernelDescriptor,
      const MCExpr *NextVGPR, const MCExpr *NextSGPR,
      const MCExpr *ReserveVCC,
      const MCExpr *ReserveFlatScr) override {
    KernelNames.insert(KernelName);
  }
};

/// Parses MCInsts and builds MIR, supporting multiple functions in one file.
class AsmToMIRLiftStreamer : public MCStreamer {
  Module &M;
  MachineModuleInfo &MMI;
  LLVMContext &LLVMCtx;
  const MCInstrInfo &MCII;
  const SourceMgr &SrcMgr;
  DenseMap<MachineInstr *, unsigned> &OrigLineMap;
  const GCNSubtarget *ST = nullptr;

  /// Names recorded by AsmToMIRLiftTargetStreamer from .amdhsa_kernel directives.
  DenseSet<StringRef> KernelNames;

  /// Maps real (non-pseudo) MC opcodes to their corresponding MIR opcode.
  DenseMap<unsigned, unsigned> MCToMIROpcodeMap;

  /// Maps non-t16 D16 lo/hi MIR opcodes → {t16Opcode, isHi}.
  /// When useRealTrue16Insts() is true, d16 load destinations are rewritten
  /// to use _lo16/_hi16 sub-registers so SIInsertWaitcnts sees distinct
  /// register units and avoids false WAW hazards between consecutive d16 loads.
  DenseMap<unsigned, std::pair<unsigned, bool>> D16NonT16ToT16;

  /// Set of MC opcodes that are D16 HI variants. When MCToMIROpcodeMap maps
  /// a HI MC opcode to a t16 MIR opcode that covers both lo/hi, we need this
  /// to know to apply the hi16 fixup to the destination and vdst_in.
  DenseSet<unsigned> MCHiOpcodes;

  /// Maps t16 HI MIR opcodes → non-t16 HI MIR opcode that has vdst_in named.
  /// Used by fixupD16VdstIn to look up the vdst_in operand index efficiently.
  DenseMap<unsigned, unsigned> T16HiToNonT16Hi;

  /// Map from label symbol to MachineBasicBlock, for branch edge resolution.
  /// Per-function; rebuilt for each function.
  DenseMap<MCSymbol *, MachineBasicBlock *> LabelToMBB;

  /// Collects {MCInst,LineNum} and Symbols from the callbacks.
  SmallVector<std::variant<std::pair<MCInst, unsigned>, MCSymbol *>, 256>
      CollectedMCStuff;

  /// Resolve a register name+range (e.g. "v[0:31]", "v0", "a1") to the
  /// corresponding physical register. Returns an invalid register on failure.
  MCRegister resolveRegister(StringRef Spec) const {
    const SIRegisterInfo *TRI = ST->getRegisterInfo();
    // Strip whitespace.
    Spec = Spec.trim();

    // Determine register file: 'v' = VGPR, 'a' = AGPR.
    bool IsAGPR = false;
    if (Spec.starts_with("v"))
      IsAGPR = false;
    else if (Spec.starts_with("a"))
      IsAGPR = true;
    else
      return MCRegister();

    StringRef Rest = Spec.drop_front(1);

    unsigned Lo, Hi;
    if (Rest.starts_with("[")) {
      // Range: v[lo:hi] or a[lo:hi].
      Rest = Rest.drop_front(1); // drop '['
      StringRef LoStr, HiStr;
      std::tie(LoStr, HiStr) = Rest.split(':');
      HiStr = HiStr.rtrim("]");
      if (LoStr.getAsInteger(10, Lo) || HiStr.getAsInteger(10, Hi) || Lo > Hi)
        return MCRegister();
    } else {
      // Single register: v0, a1, etc.
      if (Rest.getAsInteger(10, Lo))
        return MCRegister();
      Hi = Lo;
    }

    unsigned NumRegs = Hi - Lo + 1;
    MCRegister BaseReg = IsAGPR ? MCRegister(AMDGPU::AGPR0 + Lo)
                                : MCRegister(AMDGPU::VGPR0 + Lo);
    if (NumRegs == 1)
      return BaseReg;

    // Find the super-register tuple covering [Lo, Hi].
    unsigned BitWidth = NumRegs * 32;
    const TargetRegisterClass *RC =
        IsAGPR ? TRI->getAGPRClassForBitWidth(BitWidth)
               : TRI->getVGPRClassForBitWidth(BitWidth);
    if (!RC)
      return MCRegister();
    return TRI->getMatchingSuperReg(BaseReg, AMDGPU::sub0, RC);
  }

  /// Create a new MachineFunction with the given name and make it current.
  MachineFunction *createMF(StringRef Name) {
    FunctionType *FTy = FunctionType::get(Type::getVoidTy(LLVMCtx), false);
    Function *F = Function::Create(FTy, GlobalValue::ExternalLinkage,
                                   Name, &M);
    bool IsKernel = KernelNames.count(Name) > 0;
    F->setCallingConv(IsKernel ? CallingConv::AMDGPU_KERNEL : CallingConv::C);
    BasicBlock *BB = BasicBlock::Create(LLVMCtx, "", F);
    new UnreachableInst(LLVMCtx, BB);

    MachineFunction *MF = &MMI.getOrCreateMachineFunction(*F);
    ST = &MF->getSubtarget<GCNSubtarget>();
    auto &Props = MF->getProperties();
    Props.setNoVRegs().resetIsSSA().setNoPHIs().resetTracksLiveness();
    return MF;
  }

  unsigned getOpcode(const MCInst &MCI) const {
    unsigned Opc = MCI.getOpcode();
    auto It = MCToMIROpcodeMap.find(MCI.getOpcode());
    if (It != MCToMIROpcodeMap.end())
      Opc = It->second;

    // s_setpc_b64 using the link register s[30:31] is a function return.
    // Map it to S_SETPC_B64_return so the wait insertion pass treats it as a
    // return and inserts required waits before it. s_setpc_b64 with any other
    // register is an indirect branch and must not be remapped.
    if (Opc == AMDGPU::S_SETPC_B64 && MCI.getNumOperands() >= 1 &&
        MCI.getOperand(0).isReg() &&
        MCI.getOperand(0).getReg() == AMDGPU::SGPR30_SGPR31)
      Opc = AMDGPU::S_SETPC_B64_return;
    return Opc;
  }

  MachineInstr *createMachineInstr(const MCInst &MCI, MachineBasicBlock &MBB,
                                   MachineBasicBlock::iterator Where) {
    unsigned Opcode = getOpcode(MCI);

    const MCInstrDesc &Desc = MCII.get(Opcode);
    MachineInstrBuilder MIB = BuildMI(MBB, Where, DebugLoc(), Desc);
    for (unsigned OpIdx = 0, E = MCI.getNumOperands(); OpIdx < E; ++OpIdx) {
      const MCOperand &Op = MCI.getOperand(OpIdx);
      if (Op.isReg()) {
        const bool IsDef = OpIdx < Desc.getNumDefs();
        const MCOperandInfo &OpInfo = Desc.operands().begin()[OpIdx];
        RegState Flags = {};
        if (IsDef && !OpInfo.isOptionalDef())
          Flags |= RegState::Define;
        MIB.addReg(Op.getReg(), Flags);
      } else if (Op.isImm()) {
        MIB.addImm(Op.getImm());
      } else if (Op.isExpr()) {
        if (Op.getExpr()->getKind() == MCExpr::SymbolRef) {
          MCSymbol *Sym = const_cast<MCSymbol *>(
              &cast<MCSymbolRefExpr>(Op.getExpr())->getSymbol());
          MIB.addSym(Sym);
        }
        // Other expression types are not yet supported.
      }
    }

    // MIR instrs may have operands not present in the MC encoding (e.g. IsAsync
    // on MUBUF LDS loads, which is encoded implicitly). Pad them with defaults
    // so the MachineInstr operand count matches what is expected by MIR.
    unsigned NumMCOps = MCI.getNumOperands();
    unsigned NumMIROps = Desc.getNumOperands();
    for (unsigned OpIdx = NumMCOps; OpIdx < NumMIROps; ++OpIdx) {
      const MCOperandInfo &OpInfo = Desc.operands().begin()[OpIdx];
      if (OpInfo.RegClass >= 0)
        MIB.addReg(0); // implicit/elided register operand
      else
        MIB.addImm(0); // immediate or custom bit operand (e.g. IsAsync)
    }
    MachineInstr *MI = MIB.getInstr();
    if (ST && ST->useRealTrue16Insts()) {
      fixupD16Destination(*MI);
      fixupD16VdstIn(*MI, MCI.getOpcode());
    }
    return MI;
  }

  /// Fix up d16 lo/hi load destinations on true16 targets.
  /// Non-t16 D16 instructions write a full 32-bit VGPR, causing SIInsertWaitcnts
  /// to see a WAW hazard between consecutive d16 lo and hi loads to the same
  /// VGPR. By switching to the t16 opcode and using _lo16/_hi16 sub-registers,
  /// SIInsertWaitcnts sees distinct register units and skips the false hazard.
  void fixupD16Destination(MachineInstr &MI) {
    auto It = D16NonT16ToT16.find(MI.getOpcode());
    if (It == D16NonT16ToT16.end())
      return;
    unsigned T16Opc = It->second.first;
    bool IsHi = It->second.second;
    const SIRegisterInfo &TRI = *ST->getRegisterInfo();
    Register FullReg = MI.getOperand(0).getReg();
    unsigned SubIdx = IsHi ? AMDGPU::hi16 : AMDGPU::lo16;
    Register SubReg = TRI.getSubReg(FullReg, SubIdx);
    if (!SubReg.isValid())
      return;
    MI.setDesc(MCII.get(T16Opc));
    MI.getOperand(0).setReg(SubReg);

    // For HI variants, also fix the vdst_in tied operand. It carries the
    // existing VGPR value so the lo16 half is preserved. Using the full
    // $vgpr0 would pull in $vgpr0_lo16's pending vmcnt score and cause a
    // spurious wait — $vgpr0_hi16 correctly scopes the dependency.
    if (IsHi) {
      // The t16 opcode doesn't register vdst_in as a named operand, but the
      // operand layout is the same as the non-t16 HI opcode. Look up the index
      // from the original (non-t16) HI opcode which does have it named.
      unsigned OrigHiOpc = It->first; // the non-t16 HI opcode key
      int VdstInIdx =
          AMDGPU::getNamedOperandIdx(OrigHiOpc, AMDGPU::OpName::vdst_in);
      if (VdstInIdx >= 0 && VdstInIdx < (int)MI.getNumOperands()) {
        MachineOperand &VdstIn = MI.getOperand(VdstInIdx);
        if (VdstIn.isReg()) {
          Register HiReg = TRI.getSubReg(VdstIn.getReg(), AMDGPU::hi16);
          if (HiReg.isValid())
            VdstIn.setReg(HiReg);
        }
      }
    }
  }

  /// Fix up the vdst_in tied operand for t16 D16 HI instructions.
  /// These may arrive already as _t16 opcodes (via MCToMIROpcodeMap) but with
  /// $vgpr0 as vdst_in instead of $vgpr0_hi16. Using $vgpr0 pulls in the
  /// lo16 pending vmcnt score and causes spurious waits.
  /// \p MCOpc is the original MC opcode from the MCInst (before MIR mapping).
  void fixupD16VdstIn(MachineInstr &MI, unsigned MCOpc) {
    unsigned MIROpc = MI.getOpcode();
    // The t16 opcode may not register vdst_in as a named operand. Use the
    // non-t16 HI opcode (which does have it named) for the index lookup.
    auto MapIt = T16HiToNonT16Hi.find(MIROpc);
    unsigned LookupOpc = (MapIt != T16HiToNonT16Hi.end()) ? MapIt->second : MIROpc;
    int VdstInIdx =
        AMDGPU::getNamedOperandIdx(LookupOpc, AMDGPU::OpName::vdst_in);
    if (VdstInIdx < 0 || VdstInIdx >= (int)MI.getNumOperands())
      return;
    MachineOperand &VdstIn = MI.getOperand(VdstInIdx);
    if (!VdstIn.isReg())
      return;
    // Only fixup if this is a HI variant — determined by either:
    // 1. The MIR opcode being in T16HiOpcodes AND the MC opcode being a HI MC.
    // 2. The destination was already fixed to _hi16 by fixupD16Destination.
    bool IsHi = MCHiOpcodes.count(MCOpc) ||
                AMDGPU::isHi16Reg(MI.getOperand(0).getReg(), *ST->getRegisterInfo());
    if (!IsHi)
      return;
    const SIRegisterInfo &TRI = *ST->getRegisterInfo();
    Register HiReg = TRI.getSubReg(VdstIn.getReg(), AMDGPU::hi16);
    if (HiReg.isValid())
      VdstIn.setReg(HiReg);
  }

  /// Resolve branch target edges after all instructions are emitted.
  void addMBBSuccessors(MachineFunction *MF) {
    MachineInstr *LastMI = nullptr;
    for (MachineBasicBlock &MBB : *MF) {
      for (MachineInstr &MI : MBB) {
        if (!MI.isBranch())
          continue;
        // Add successors for label operands.
        for (MachineOperand &MO : MI.operands()) {
          if (!MO.isMCSymbol())
            continue;
          MCSymbol *Sym = MO.getMCSymbol();
          auto It = LabelToMBB.find(Sym);
          if (It == LabelToMBB.end())
            continue;
          MachineBasicBlock *Target = It->second;
          if (!llvm::is_contained(MBB.successors(), Target))
            MBB.addSuccessor(Target);

          // Replace label with actual block.
          MO = MachineOperand::CreateMBB(Target);
        }

        // If it is an unconditional branch, we need to add the fallthru successor
        if (MI.isConditionalBranch()) {
          MachineBasicBlock *FallThruMBB = MBB.getNextNode();
          tryAddMBBSuccessor(MBB, *FallThruMBB);
        }
        LastMI = &MI;
      }
    }
  }

  /// Remove empty unreachable MBBs.
  void removeUnreachableEmptyMBBs(MachineFunction *MF) {
    SmallVector<MachineBasicBlock *, 4> ToRemove;
    for (MachineBasicBlock &MBB : *MF) {
      if (&MBB == &MF->front())
        continue;
      if (MBB.empty() && MBB.pred_empty() && MBB.succ_empty())
        ToRemove.push_back(&MBB);
    }
    for (MachineBasicBlock *MBB : ToRemove)
      MBB->eraseFromParent();
  }

  SetVector<MCSymbol *> GlobalSymbols;

public:
  DenseSet<StringRef> &getKernelNames() { return KernelNames; }

  AsmToMIRLiftStreamer(MCContext &Ctx, Module &M, MachineModuleInfo &MMI,
                       LLVMContext &LLVMCtx, const MCInstrInfo &MCII,
                       const SourceMgr &SrcMgr,
                       DenseMap<MachineInstr *, unsigned> &OrigLineMap,
                       const SIInstrInfo &TII)
      : MCStreamer(Ctx), M(M), MMI(MMI), LLVMCtx(LLVMCtx), MCII(MCII),
        SrcMgr(SrcMgr), OrigLineMap(OrigLineMap) {
    // Build reverse map: MC opcode to MIR opcode.
    // Also build D16NonT16ToT16: for each t16 D16 opcode, record the reverse
    // mapping from its non-t16 lo/hi variants so we can fix up destinations.
    unsigned NumOpcodes = MCII.getNumOpcodes();
    for (unsigned MIROpc = 0; MIROpc < NumOpcodes; ++MIROpc) {
      if (!MCII.get(MIROpc).isPseudo())
        continue;
      if (SIInstrInfo::getNonSoftWaitcntOpcode(MIROpc) != MIROpc)
        continue;
      int MCOpc = TII.pseudoToMCOpcode(MIROpc);
      if (MCOpc != -1)
        MCToMIROpcodeMap.try_emplace(MCOpc, MIROpc);
      // If MIROpc is a t16 D16 opcode, record reverse mappings for its
      // non-t16 lo/hi variants so createMachineInstr can fix destinations.
      if (const auto *Info = AMDGPU::getT16D16Helper(MIROpc)) {
        D16NonT16ToT16.try_emplace(Info->LoOp, MIROpc, /*isHi=*/false);
        D16NonT16ToT16.try_emplace(Info->HiOp, MIROpc, /*isHi=*/true);
        // Record the MC opcode of HiOp so fixupD16VdstIn can identify HI
        // variants that arrive already as t16 via MCToMIROpcodeMap.
        int MCHiOpc = TII.pseudoToMCOpcode(Info->HiOp);
        if (MCHiOpc != -1)
          MCHiOpcodes.insert(MCHiOpc);
        // Map t16 → non-t16 HI for vdst_in named-operand lookup.
        T16HiToNonT16Hi.try_emplace(MIROpc, Info->HiOp);
      }
    }
    // Defer creating the first MachineFunction until the first label or
    // instruction so the correct name (and thus CallingConv) is known.
  }

  bool emitSymbolAttribute(MCSymbol *Symbol, MCSymbolAttr Attr) override {
    if (Attr == MCSA_ELF_TypeFunction || Attr == MCSA_Global)
      GlobalSymbols.insert(Symbol);
    return true;
  }

  void emitLabel(MCSymbol *Symbol, SMLoc Loc = SMLoc()) override {
    CollectedMCStuff.push_back(Symbol);
  }

  void emitInstruction(const MCInst &MCI,
                       const MCSubtargetInfo &) override {
    SMLoc Loc = getStartTokLoc();
    unsigned LineNum = 0;
    if (Loc.isValid())
      LineNum = SrcMgr.FindLineNumber(Loc);
    CollectedMCStuff.push_back(std::make_pair(MCI, LineNum));
  }
  void emitCommonSymbol(MCSymbol *, uint64_t, Align) override {}
  void emitZerofill(MCSection *, MCSymbol *, uint64_t, Align,
                    SMLoc) override {}

  void tryAddMBBSuccessor(MachineBasicBlock &FromBB, MachineBasicBlock &ToBB) {
    if (find(FromBB.successors(), &ToBB) == FromBB.successors().end())
      FromBB.addSuccessor(&ToBB);
  }

  SmallVector<MachineFunction *> generateMIR() {
    SmallVector<MachineFunction *> MFs;

    DenseMap<StringRef, MachineFunction *> NameToFnMap;
    // First create all functions.
    auto CreateFn = [&](StringRef FnName) {
      MachineFunction *MF = createMF(FnName);
      MFs.push_back(MF);
      NameToFnMap[FnName] = MF;
    };
    bool MissingAsmFn = (GlobalSymbols.empty() && KernelNames.empty()) ||
                        std::holds_alternative<std::pair<MCInst, unsigned>>(
                            *CollectedMCStuff.begin());
    if (MissingAsmFn) {
      // If the assembly contains no global symbols (usually in tests), then
      // create a default function.
      CreateFn("amdgpu_fn");
    } else {
      // Else create a function for each global symbol.
      for (MCSymbol *Symbol : GlobalSymbols) {
        CreateFn(Symbol->getName());
      }
    }

    MachineFunction *ParentMF =
        MissingAsmFn ? NameToFnMap.begin()->second : nullptr;
    MachineBasicBlock *CurMBB = nullptr;
    MachineInstr *LastMI = nullptr;
    // Go over collected symbols/instrs and create MBBs and instrs.
    for (const auto &Variant : CollectedMCStuff) {
      if (std::holds_alternative<MCSymbol *>(Variant)) {
        // If it's a label, create a new BB.
        MCSymbol *Symbol = std::get<MCSymbol *>(Variant);
        StringRef SymbolName = Symbol->getName();
        auto It = NameToFnMap.find(SymbolName);
        if (It != NameToFnMap.end()) {
          ParentMF = It->second;
          // We switched to a new function, so reset the state.
          LastMI = nullptr;
          CurMBB = nullptr;
        }

        MachineBasicBlock *MBB = ParentMF->CreateMachineBasicBlock();
        ParentMF->push_back(MBB);
        LabelToMBB[Symbol] = MBB;

        if (LastMI && !LastMI->isBranch() && !LastMI->isBarrier()) {
          // Last block does not have a branch or barrier. This means that there
          // is a fall-thru edge between LastMI's block and this.
          // Note: S_ENDPGM is a barrier (not a branch), so it must not get a
          // fall-through edge to the next label.
          auto &LastBB = *LastMI->getParent();
          tryAddMBBSuccessor(LastBB, *MBB);
        }

        CurMBB = MBB;
        LastMI = nullptr;
        continue;
      }
      if (std::holds_alternative<std::pair<MCInst, unsigned>>(Variant)) {
        // If it's an instruction create a new instr in the current BB.
        const auto &[MCI, LineNum] =
            std::get<std::pair<MCInst, unsigned>>(Variant);

        // If the last emitted MI was a conditional branch, then create a
        // fall-thru bb.
        const MCInstrDesc &MCID = MCII.get(MCI.getOpcode());
        if ((LastMI && LastMI->isConditionalBranch() && !MCID.isBranch()) ||
            !CurMBB) {
          // It is common for fall-thrus after a conditional branch to not have
          // a label. In such cases we need to split the MBB.
          // This is typically an unconditional branch with no branch after it
          //   bb.0:
          //     CondBr LABEL
          //   bb.1:
          //     ...
          //
          // If there is a conditional branch with an unconditional branch after
          // it this should come with a label, otherwise it would be
          // unreachable.
          //   bb.0:
          //     CondBr LABEL
          //     br
          //   bb.1:
          //     ...
          MachineBasicBlock *MBB = ParentMF->CreateMachineBasicBlock();
          ParentMF->push_back(MBB);
          CurMBB = MBB;
        }
        MachineInstr *MI = createMachineInstr(MCI, *CurMBB, CurMBB->end());
        if (LineNum != 0)
          OrigLineMap[MI] = LineNum;
        LastMI = MI;
        continue;
      }
    }

    // Update MIR control flow and finalize all parsed functions.
    for (MachineFunction *MF : MFs) {
      addMBBSuccessors(MF);

      // If we find unconnected MBBs, connect them to indirect branches.
      if (ConnectIndirectBranchesToUnconnectedMBBs) {
        SmallVector<MachineBasicBlock *> UnconnectedMBBs;
        SmallVector<MachineInstr *> IndirectBranches;
        for (MachineBasicBlock &MBB : *MF) {
          if (MBB.pred_empty())
            UnconnectedMBBs.push_back(&MBB);
          for (MachineInstr &MI : MBB) {
            if (MI.isIndirectBranch())
              IndirectBranches.push_back(&MI);
          }
        }
        for (MachineInstr *IndBr : IndirectBranches) {
          MachineBasicBlock *IndBrMBB = IndBr->getParent();
          for (MachineBasicBlock *UnconnectedMBB : UnconnectedMBBs)
            IndBrMBB->addSuccessor(UnconnectedMBB);
        }
      }

      removeUnreachableEmptyMBBs(MF);
    }

    CollectedMCStuff.clear();
    return MFs;
  }
};

} // namespace

static StringRef deduceMCPUFromTriple(const Triple &Trpl) {
  if (StringRef Name = AMDGPU::getArchNameFromSubArch(Trpl.getSubArch());
      !Name.empty())
    return Name;
  return Trpl.getOS() == Triple::AMDHSA ? "generic-hsa" : "generic";
}

AsmToMIRLift::AsmToMIRLift(StringRef TripleStr, StringRef UserMCPU) {
  Trpl = Triple(TripleStr);

  std::string Err;
  TheTarget = TargetRegistry::lookupTarget("", Trpl, Err);
  if (!TheTarget)
    reportFatalUsageError(
        Twine("Failed to look up AMDGPU target for Triple '") + TripleStr +
        "': " + Err);

  MCTargetOptions MCOptions;
  MRI = std::unique_ptr<MCRegisterInfo>(TheTarget->createMCRegInfo(Trpl));
  MAI = std::unique_ptr<MCAsmInfo>(
      TheTarget->createMCAsmInfo(*MRI, Trpl, MCOptions));
  MCII = std::unique_ptr<MCInstrInfo>(TheTarget->createMCInstrInfo());
  StringRef MCPU = UserMCPU.empty() ? deduceMCPUFromTriple(Trpl) : UserMCPU;
  STI = std::unique_ptr<MCSubtargetInfo>(
      TheTarget->createMCSubtargetInfo(Trpl, MCPU, ""));

  SrcMgr = std::make_unique<SourceMgr>();
  Ctx = std::make_unique<MCContext>(Trpl, *MAI, *MRI, *STI, SrcMgr.get());
  MOFI = std::make_unique<MCObjectFileInfo>();
  MOFI->initMCObjectFileInfo(*Ctx, /*PIC=*/false);
  Ctx->setObjectFileInfo(MOFI.get());

  IP = std::unique_ptr<MCInstPrinter>(
      TheTarget->createMCInstPrinter(Trpl, 0, *MAI, *MCII, *MRI));

  // CodeGen layer.
  const TargetOptions TargOpts;
  TM = std::unique_ptr<TargetMachine>(TheTarget->createTargetMachine(
      Trpl, MCPU, /*Features=*/"", TargOpts, Reloc::Model::Static));
  if (!TM)
    reportFatalUsageError(Twine("Failed to create TargetMachine for CPU '") +
                          MCPU + "'");

  LLVMCtx = std::make_unique<LLVMContext>();
  M = std::make_unique<Module>("amdgpu-wait-verifier", *LLVMCtx);
  M->setDataLayout(TM->createDataLayout());
  M->setTargetTriple(Trpl);

  MMIWP = std::make_unique<MachineModuleInfoWrapperPass>(TM.get());

  // Initialize BaseST once so we can get TII without needing a MachineFunction.
  FunctionType *FTy = FunctionType::get(Type::getVoidTy(*LLVMCtx), false);
  Function *F = Function::Create(FTy, GlobalValue::ExternalLinkage,
                                 "__mirgen_init", M.get());
  BaseST = static_cast<const GCNSubtarget *>(TM->getSubtargetImpl(*F));
  F->eraseFromParent();


  // Register passes.
  Passes.push_back(std::make_unique<MemOperandSynthesizer>("memop-synth"));
}

void AsmToMIRLift::runMIRPasses(ArrayRef<MachineFunction *> MFs) {
  for (MachineFunction *MF : MFs) {
    // Runs passes listed in MIRPasses, or all if empty.
    for (auto &PassPtr : Passes) {
      if (MIRPasses.empty() || is_contained(MIRPasses, PassPtr->getName()))
        PassPtr->run(*MF);
    }
  }
}

SmallVector<MachineFunction *> AsmToMIRLift::parseAsm(StringRef AsmText,
                                                      StringRef ModuleName) {
  *SrcMgr = SourceMgr();
  SrcMgr->AddNewSourceBuffer(MemoryBuffer::getMemBuffer(AsmText), SMLoc());

  bool HadRealError = false;
  SrcMgr->setDiagHandler(
      [](const SMDiagnostic &Diag, void *Ctx) {
        StringRef Msg = Diag.getMessage();
        if (Msg.contains("unknown directive"))
          return;
        // Suppress .amdhsa_kernel field validation errors — we only care about
        // instruction parsing, not kernel descriptor metadata.
        if (Msg.contains("amdhsa_") || Msg.contains("user_sgpr") ||
            Msg.contains("next_free"))
          return;
        Diag.print(nullptr, errs());
        *static_cast<bool *>(Ctx) = true;
      },
      &HadRealError);

  // Reset Module and MachineModuleInfo for a fresh parse.
  M = std::make_unique<Module>(ModuleName, *LLVMCtx);
  M->setDataLayout(TM->createDataLayout());
  M->setTargetTriple(Trpl);
  MMIWP = std::make_unique<MachineModuleInfoWrapperPass>(TM.get());
  // doInitialization sets MachineModuleInfo::TheModule, which is required by
  // passes like SIMemoryLegalizer that call MMI.getModule().
  MMIWP->doInitialization(*M);

  OrigLineMap.clear();

  const SIInstrInfo *TII = BaseST->getInstrInfo();

  AsmToMIRLiftStreamer Streamer(*Ctx, *M, MMIWP->getMMI(), *LLVMCtx, *MCII,
                                *SrcMgr, OrigLineMap, *TII);

  // Attach a AsmToMIRLiftTargetStreamer so that directives like .amdgcn_target work
  // correctly during parsing.
  // AsmToMIRLiftStreamer takes ownership via MCTargetStreamer constructor.
  auto *TS = new AsmToMIRLiftTargetStreamer(Streamer, Streamer.getKernelNames());
  TS->initializeTargetID(*STI);

  std::unique_ptr<MCAsmParser> Parser(
      createMCAsmParser(*SrcMgr, *Ctx, Streamer, *MAI));
  std::unique_ptr<MCTargetAsmParser> TAP(
      TheTarget->createMCAsmParser(*STI, *Parser, *MCII));
  Parser->setTargetParser(*TAP);

  // This calls the Streamer callbacks.
  Parser->Run(false);
  if (HadRealError)
    reportFatalUsageError(Twine("Failed to parse assembly"));

  SmallVector<MachineFunction *> MFs = Streamer.generateMIR();

  for (MachineFunction *MF : MFs) {
    MF->getRegInfo().freezeReservedRegs();
    ST = &MF->getSubtarget<GCNSubtarget>();
    // Sync IsEntryFunction with the CallingConv we assigned at parse time.
    // The MachineFunction was constructed before we knew the real CallingConv,
    // so SIMachineFunctionInfo may have the wrong value.
    CallingConv::ID CC = MF->getFunction().getCallingConv();
    bool IsKernel = AMDGPU::isEntryFunctionCC(CC);
    MF->getInfo<SIMachineFunctionInfo>()->setIsEntryFunction(IsKernel);

    // Shader entry functions (VS, PS, GS, etc.) return via SI_RETURN_TO_EPILOG
    // which emits no assembly text. The tool cannot detect shader calling
    // conventions from assembly alone (no .amdhsa_kernel descriptor), so we
    // apply this to any function whose last non-empty block has no return
    // terminator. Without it, SIInsertWaitcnts has no return instruction to
    // anchor the final vmcnt wait against.
    if (EmitMissingReturns) {
      const SIInstrInfo *MFTii = ST->getInstrInfo();
      // Only add SI_RETURN_TO_EPILOG if the last non-empty block's last
      // instruction is NOT a branch. If the function ends with a branch (even
      // conditional), it already has explicit control flow to its exit and does
      // not need a synthetic return. This avoids adding SI_RETURN_TO_EPILOG to
      // C callables that end with a conditional branch to their own epilog label.
      MachineBasicBlock *LastNonEmpty = nullptr;
      for (MachineBasicBlock &MBB : *MF)
        if (!MBB.empty())
          LastNonEmpty = &MBB;
      bool NeedsReturn = LastNonEmpty &&
                         !LastNonEmpty->back().isReturn() &&
                         !LastNonEmpty->back().isBranch();
      if (NeedsReturn) {
        // Use MF->back() (the last MBB, possibly empty after a conditional branch
        // split) rather than the last non-empty MBB. The split creates an empty
        // fall-through MBB as the exit — SI_RETURN_TO_EPILOG belongs there, not
        // appended to the branch block.
        MachineBasicBlock *LastMBB = &MF->back();
        BuildMI(*LastMBB, LastMBB->end(), DebugLoc(),
                MFTii->get(AMDGPU::SI_RETURN_TO_EPILOG));
      }
    }
  }

  return MFs;
}

SmallVector<MachineFunction *>
AsmToMIRLift::parseAsmFile(StringRef Path, StringRef ModuleName) {
  ErrorOr<std::unique_ptr<MemoryBuffer>> BufOrErr =
      MemoryBuffer::getFileOrSTDIN(Path);
  if (std::error_code EC = BufOrErr.getError())
    reportFatalUsageError(Twine("Failed to read '") + Path +
                          "': " + EC.message());

  return parseAsm((*BufOrErr)->getBuffer(), ModuleName);
}

SmallVector<MachineFunction *> AsmToMIRLift::run(StringRef AsmText,
                                                 StringRef ModuleName) {
  auto MFs = parseAsmFile(AsmText, ModuleName);

  runMIRPasses(MFs);

  return MFs;
}

void AsmToMIRLift::lowerToAsm(raw_ostream &OS) {
  buffer_ostream BOS(OS);

  legacy::PassManager PM;

  TargetLibraryInfoImpl TLIImpl(Trpl);
  PM.add(new TargetLibraryInfoWrapperPass(TLIImpl));

  // addAsmPrinter requires a TargetPassConfig to already be in the PM.
  TargetPassConfig *TPC = TM->createPassConfig(PM);
  PM.add(TPC);

  // Pass the existing MachineModuleInfo so the AsmPrinter sees our already-
  // modified MachineFunction. PM takes ownership of MMIWP.
  MachineModuleInfoWrapperPass *RawMMIWP = MMIWP.release();
  PM.add(RawMMIWP);

  TPC->setInitialized();

  if (TM->addAsmPrinter(PM, BOS, nullptr, CodeGenFileType::AssemblyFile, *Ctx))
    reportFatalUsageError("Cannot add AsmPrinter for assembly output");

  PM.run(*M);
}

void AsmToMIRLift::printAsm(MachineInstr &MI, raw_ostream &OS) {
  // Map the MIR (pseudo) opcode to the real MC opcode for this subtarget.
  const SIInstrInfo *TII = ST->getInstrInfo();
  int MCOpc = TII->pseudoToMCOpcode(MI.getOpcode());
  if (MCOpc == -1)
    MCOpc = MI.getOpcode(); // already a real opcode, use as-is

  MCInst MCI;
  MCI.setOpcode(MCOpc);

  // Convert explicit MachineOperands to MCOperands. Skip implicit operands
  // (they are not part of the encoding).
  const MCInstrDesc &MCID = MCII->get(MCOpc);
  unsigned NumExplicit = MCID.getNumOperands();
  unsigned OpIdx = 0;
  for (const MachineOperand &MO : MI.explicit_operands()) {
    if (OpIdx >= NumExplicit)
      break;
    if (MO.isReg())
      MCI.addOperand(MCOperand::createReg(MO.getReg()));
    else if (MO.isImm())
      MCI.addOperand(MCOperand::createImm(MO.getImm()));
    ++OpIdx;
  }

  IP->printInst(&MCI, 0, "", *STI, OS);
}

MachineModuleInfo &AsmToMIRLift::getMachineModuleInfo() const {
  return MMIWP->getMMI();
}

/// Returns the original line of \p MI, or the line number of the closest
/// instruction to it.
std::pair<unsigned, AsmToMIRLift::Where>
AsmToMIRLift::getOrigLineNum(MachineInstr *MI) const {
  auto It = OrigLineMap.find(MI);
  if (It != OrigLineMap.end())
    return {It->second, Where::At};
  // Look for a neighboring instr that we can use to look up its line number.
  // There may be multiple waits back-to-back so these need to be skipped.
  for (MachineInstr *RunnerMI = MI; RunnerMI;
       RunnerMI = RunnerMI->getPrevNode()) {
    auto It = OrigLineMap.find(RunnerMI);
    if (It != OrigLineMap.end())
      return {It->second, Where::Before};
  }

  for (MachineInstr *RunnerMI = MI->getNextNode(); RunnerMI;
       RunnerMI = RunnerMI->getNextNode()) {
    auto It = OrigLineMap.find(RunnerMI);
    if (It != OrigLineMap.end())
      return {It->second, Where::After};
  }

  llvm_unreachable("Should have found a line number by now!");
}
