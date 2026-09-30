//===- WaitAnalyzer.h - Collect missing wait instructions -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Runs SIInsertWaitcnts on a MachineFunction and returns the set of wait
// instructions that were inserted (i.e. missing from the original code).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_AMDGPU_WAIT_SANITIZER_WAITANALYZER_H
#define LLVM_TOOLS_AMDGPU_WAIT_SANITIZER_WAITANALYZER_H

#include "SIInstrInfo.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/Support/CommandLine.h"

class WaitAnalyzer {
  const llvm::SIInstrInfo &TII;

public:
  enum class WaitDiffTy {
    Missing,
    ModifiedTighter,
    ModifiedRelaxed,
    Deleted,
  };

  static llvm::StringRef waitDiffTyToStr(WaitDiffTy Ty) {
    switch (Ty) {
    case WaitDiffTy::Missing:
      return "Missing";
    case WaitDiffTy::ModifiedTighter:
      return "ModifiedTighter";
    case WaitDiffTy::ModifiedRelaxed:
      return "ModifiedRelaxed";
    case WaitDiffTy::Deleted:
      return "Deleted";
    }
    llvm_unreachable("Unhandled Ty");
  }
  /// Describes a missing or modified wait.
  struct MissingOrModified {
    llvm::MachineInstr *MI;
    WaitDiffTy Ty;
    LLVM_DUMP_METHOD void dump() const;
  };

  WaitAnalyzer(const llvm::SIInstrInfo &TII) : TII(TII) {}

  llvm::SmallVector<MissingOrModified>
  collectMissingWaits(llvm::MachineFunction &MF, llvm::MachineModuleInfo &MMI,
                      bool EnableMemoryWaits);

  /// Insert waits emitted by ISel (e.g. S_WAITCNT after GWS on GFX9+).
  static void insertWaitsEmittedByIsel(llvm::MachineFunction &MF);
};

namespace llvm {
/// Run a custom pass pipeline for testing.
void runCustomPipeline(MachineFunction &MF, MachineModuleInfo &MMI,
                       StringRef Pipeline);

cl::OptionCategory &getWaitAnalyzerCategory();
} // namespace llvm

#endif // LLVM_TOOLS_AMDGPU_WAIT_SANITIZER_WAITANALYZER_H
