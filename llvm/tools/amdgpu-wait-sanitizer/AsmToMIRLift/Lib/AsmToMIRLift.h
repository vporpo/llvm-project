//===- AsmToMIRLift.h - Lift asm to MIR -------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Sets up the MIR infrastructure for an AMDGPU target and provides methods to
// parse assembly text directly into MIR.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_AMDGPU_WAIT_VERIFIER_ASMTOMIRLIFT_ASMTOMIRLIFT_H
#define LLVM_TOOLS_AMDGPU_WAIT_VERIFIER_ASMTOMIRLIFT_ASMTOMIRLIFT_H

#include "GCNSubtarget.h"
#include "Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/TargetParser/Triple.h"
#include <memory>


namespace llvm {

cl::OptionCategory &getAsmToMIRLiftCategory();

class LLVMContext;
class MachineFunction;
class MachineInstr;
class MachineModuleInfo;
class MachineModuleInfoWrapperPass;
class MCContext;
class MCAsmInfo;
class MCInstrInfo;
class MCInstPrinter;
class MCObjectFileInfo;
class MCRegisterInfo;
class MCSubtargetInfo;
class Module;
class TargetMachine;
class Target;

/// Owns all MC and CodeGen objects needed for parsing AMDGPU assembly into MIR.
class AsmToMIRLift {
  std::unique_ptr<MCRegisterInfo> MRI;
  std::unique_ptr<MCAsmInfo> MAI;
  std::unique_ptr<MCInstrInfo> MCII;
  std::unique_ptr<MCSubtargetInfo> STI;
  std::unique_ptr<MCObjectFileInfo> MOFI;
  std::unique_ptr<MCContext> Ctx;
  std::unique_ptr<MCInstPrinter> IP;
  std::unique_ptr<SourceMgr> SrcMgr;
  const Target *TheTarget = nullptr;
  Triple Trpl;

  std::unique_ptr<LLVMContext> LLVMCtx;
  std::unique_ptr<Module> M;
  std::unique_ptr<TargetMachine> TM;
  std::unique_ptr<MachineModuleInfoWrapperPass> MMIWP;
  const GCNSubtarget *ST = nullptr;
  /// Subtarget obtained at construction time, used to get TII for opcode maps.
  const GCNSubtarget *BaseST = nullptr;

  /// Maps each parsed MachineInstr to its 1-based line number in the original
  /// source file. Populated during parseAsm / parseAsmFile.
  DenseMap<MachineInstr *, unsigned> OrigLineMap;

  SmallVector<std::unique_ptr<AsmToMIRLiftPass>> Passes;

  /// Parse assembly text into one MachineFunction per kernel found.
  SmallVector<MachineFunction *> parseAsm(StringRef AsmText,
                                          StringRef ModuleName = "TestModule");

  /// Parse assembly from a file (or stdin if Path is "-").
  SmallVector<MachineFunction *> parseAsmFile(StringRef Path,
                                              StringRef ModuleName = "TestModule");

  void runMIRPasses(ArrayRef<MachineFunction *> MFs);
  friend class AsmToMIRLiftDriver;

public:
  AsmToMIRLift() = delete;
  AsmToMIRLift(const AsmToMIRLift &) = delete;
  ~AsmToMIRLift();
  AsmToMIRLift(StringRef TripleStr, StringRef MCPU="");
  AsmToMIRLift &operator=(const AsmToMIRLift &) = delete;

  SmallVector<MachineFunction *> run(StringRef AsmText,
                                     StringRef ModuleName = "TestModule");

  /// Lower the current MachineFunction back to assembly text, writing to \p OS.
  void lowerToAsm(raw_ostream &OS);
  /// Print a single MI in assembly form.
  void printAsm(MachineInstr &MI, raw_ostream &OS);

  const MCInstrInfo &getMCInstrInfo() const { return *MCII; }
  const MCSubtargetInfo &getMCSubtargetInfo() const { return *STI; }
  const GCNSubtarget &getSubtarget() const { return *ST; }
  MCInstPrinter *getMCInstPrinter() const { return IP.get(); }
  const Triple &getTriple() const { return Trpl; }
  StringRef getCPU() const;
  TargetMachine &getTargetMachine() const { return *TM; }
  MachineModuleInfo &getMachineModuleInfo() const;

  enum class Where {
    Before,
    At,
    After,
  };

  /// Returns the original line of \p MI, or the line number of the closest
  /// instruction before it or after it, and whether it was before or after.
  std::pair<unsigned, Where> getOrigLineNum(MachineInstr *MI) const;
};

} // namespace llvm

#endif // LLVM_TOOLS_AMDGPU_WAIT_VERIFIER_ASMTOMIRLIFT_ASMTOMIRLIFT_H
