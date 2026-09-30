//===- WaitAnalyzer.cpp - Collect missing wait instructions ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "WaitAnalyzer.h"
#include "AMDGPU.h"
#include "GCNSubtarget.h"
#include "SIISelLowering.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/PassManager.h"
#include "llvm/CodeGen/PostRAHazardRecognizer.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

static cl::OptionCategory WaitAnalyzerCategory("amdgpu-wait-analyzer options");

cl::OptionCategory &llvm::getWaitAnalyzerCategory() {
  return WaitAnalyzerCategory;
}

void WaitAnalyzer::MissingOrModified::dump() const {
  dbgs() << waitDiffTyToStr(Ty) << " : " << *MI << "\n";
}

enum WaitFilter {
  Missing = 1 << 0,
  ModifiedTighter = 1 << 1,
  Correctness = Missing | ModifiedTighter,
  ModifiedRelaxed = 1 << 2,
  Modified = ModifiedTighter | ModifiedRelaxed,
  Deleted = 1 << 3,
  Performance = ModifiedRelaxed | Deleted,
  All = Missing | Modified | Deleted,
};

static cl::opt<WaitFilter> WaitFilterFlag(
    "wait-filter",
    cl::desc("Select the types of waits that should get collected"),
    cl::values(
        clEnumValN(WaitFilter::Missing, "missing",
                   "The new waits inserted by the analyzer"),
        clEnumValN(WaitFilter::ModifiedTighter, "modified-tighter",
                   "Pre-existing waits that were modified and now have "
                   "a tighter wait value"),
        clEnumValN(WaitFilter::ModifiedRelaxed, "modified-relaxed",
                   "Pre-existing waits that were modified and now have "
                   "a more relaxed wait value"),
        clEnumValN(
            WaitFilter::Correctness, "correctness",
            "All wait changes without which you get incorrect execution"),
        clEnumValN(WaitFilter::Modified, "modified-all",
                   "All pre-existing waits that were modified"),
        clEnumValN(WaitFilter::Deleted, "modified-deleted",
                   "Pre-existing waits that got deleted by the analyzer"),
        clEnumValN(WaitFilter::Performance, "performance",
                   "All wait changes that may improve performance but are not "
                   "necessary for correctness"),
        clEnumValN(WaitFilter::All, "all",
                   "Includes deleted, both types of modified and missing")),
    cl::init(Correctness), cl::cat(WaitAnalyzerCategory));

static cl::opt<bool> RunHazardRec(
    "run-hazard-rec",
    cl::desc("Controls whether we are running the post-RA hazard recognizer."),
    cl::init(true), cl::cat(WaitAnalyzerCategory));

static bool isWaitSanitizerInstr(MachineInstr &MI, const llvm::SIInstrInfo &TII) {
  unsigned Opc = MI.getOpcode();
  return TII.isWaitcnt(Opc) || Opc == AMDGPU::S_WAITCNT_DEPCTR ||
         Opc == AMDGPU::S_NOP;
}

void WaitAnalyzer::insertWaitsEmittedByIsel(MachineFunction &MF) {
  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  if (!ST.hasGWSAutoReplay())
    return;
  const SIInstrInfo &TII = *ST.getInstrInfo();
  const SITargetLowering *TLI =
      static_cast<const SITargetLowering *>(ST.getTargetLowering());
  // Snapshot GWS instructions first to avoid iterator invalidation when
  // bundleInstWithWaitcnt inserts instructions and modifies the MBB.
  SmallVector<MachineInstr *> GWSInsts;
  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : MBB)
      if (TII.isGWS(MI))
        GWSInsts.push_back(&MI);
  for (MachineInstr *MI : GWSInsts)
    TLI->bundleInstWithWaitcnt(*MI);
}

SmallVector<WaitAnalyzer::MissingOrModified>
WaitAnalyzer::collectMissingWaits(MachineFunction &MF, MachineModuleInfo &MMI,
                                   bool EnableMemoryWaits) {
  // Snapshot existing wait instructions: map each wait MI pointer to its
  // immediate value so we can detect both newly inserted waits and waits whose
  // value the pass tightened (lower immediate = stricter wait).
  DenseMap<MachineInstr *, int64_t> PreExistingWaitToImmMap;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (isWaitSanitizerInstr(MI, TII) && MI.getNumOperands() >= 1 &&
          MI.getOperand(0).isImm()) {
        auto WaitAmount = MI.getOperand(0).getImm();
        PreExistingWaitToImmMap[&MI] = WaitAmount;
      }
    }
  }

  // Insert waits emitted by ISel (e.g. S_WAITCNT bundled with GWS on GFX9+).
  // Must be after snapshotting so the new waits are not counted as pre-existing.
  insertWaitsEmittedByIsel(MF);

  // Set up the new PM analysis managers needed by SIInsertWaitcnts.
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;
  MachineFunctionAnalysisManager MFAM;

  PassBuilder PB(MF.getFunction().getContext(),
                 const_cast<TargetMachine *>(&MF.getTarget()));
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.registerMachineFunctionAnalyses(MFAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM, &MFAM);

  MAM.registerPass([&] { return MachineModuleAnalysis(MMI); });
  // Pre-compute MachineModuleAnalysis so SIMemoryLegalizerPass can fetch it
  // via getCachedResult through the ModuleAnalysisManagerMachineFunctionProxy.
  MAM.getResult<MachineModuleAnalysis>(*MF.getFunction().getParent());

  // Build and run the pass pipeline.
  MachineFunctionPassManager MFPM;
  if (EnableMemoryWaits)
    MFPM.addPass(SIMemoryLegalizerPass());
  MFPM.addPass(SIInsertWaitcntsPass());
  if (RunHazardRec)
    MFPM.addPass(PostRAHazardRecognizerPass());
  MFPM.run(MF, MFAM);

  // Collect waits that are either:
  //   - Missing:  not present before the pass ran, or
  //   - Modified: present before but with a different immediate value.
  //   - Deleted:  present before but deleted after
  SmallVector<MissingOrModified> Waits;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (!isWaitSanitizerInstr(MI, TII))
        continue;
      auto It = PreExistingWaitToImmMap.find(&MI);
      if (It == PreExistingWaitToImmMap.end()) {
        // Newly inserted wait.
        if (WaitFilterFlag & WaitFilter::Missing)
          Waits.push_back({&MI, WaitDiffTy::Missing});
      } else if (MI.getNumOperands() >= 1 && MI.getOperand(0).isImm()) {
        auto Imm = MI.getOperand(0).getImm();
        auto PreExistingImm = It->second;
        // Pre-existing wait whose immediate was lowered (more conservative).
        if (Imm < PreExistingImm) {
          if (WaitFilterFlag & WaitFilter::ModifiedTighter)
            Waits.push_back({&MI, WaitDiffTy::ModifiedTighter});
        } else if (Imm > PreExistingImm) {
          if (WaitFilterFlag & WaitFilter::ModifiedRelaxed)
            Waits.push_back({&MI, WaitDiffTy::ModifiedRelaxed});
        }

        // Delete the visited waits from the map in order to figure out which
        // ones got deleted.
        PreExistingWaitToImmMap.erase(It);
      }
    }
  }

  // These are the deleted waits.
  if (WaitFilterFlag & WaitFilter::Deleted) {
    for (auto &[Wait, Imm] : PreExistingWaitToImmMap)
      Waits.push_back({Wait, WaitDiffTy::Deleted});
  }

  return Waits;
}

namespace llvm {
void runCustomPipeline(MachineFunction &MF, MachineModuleInfo &MMI,
                       StringRef Pipeline) {
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;
  MachineFunctionAnalysisManager MFAM;

  PassBuilder PB(MF.getFunction().getContext(),
                 const_cast<TargetMachine *>(&MF.getTarget()));
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.registerMachineFunctionAnalyses(MFAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM, &MFAM);

  MAM.registerPass([&] { return MachineModuleAnalysis(MMI); });
  MAM.getResult<MachineModuleAnalysis>(*MF.getFunction().getParent());

  MachineFunctionPassManager MFPM;
  if (auto Err = PB.parsePassPipeline(MFPM, Pipeline)) {
    errs() << "Error parsing pipeline '" << Pipeline
           << "': " << toString(std::move(Err)) << "\n";
    return;
  }
  MFPM.run(MF, MFAM);
}

} // namespace llvm
