//===- AsmToMIRLiftDriver.cpp - Standalone driver for lifting asm to MIR --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Lib/AsmToMIRLift.h"
#include "llvm/CodeGen/MIRParser/MIRParser.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"

namespace llvm {

static cl::opt<std::string>
    InputFileName(cl::Positional, cl::desc("<input asm file>"), cl::init("-"),
                  cl::cat(getAsmToMIRLiftCategory()));

static cl::opt<std::string> MCPU("mcpu", cl::desc("Target CPU"), cl::init(""),
                                 cl::cat(getAsmToMIRLiftCategory()));
static cl::opt<std::string> MTriple("mtriple", cl::desc("Target Triple"),
                                    cl::init("amdgcn-amd-amdhsa"),
                                    cl::cat(getAsmToMIRLiftCategory()));

class MIRParserHelper {
  std::unique_ptr<LLVMContext> MIRCtx;
  std::unique_ptr<Module> MIRModule;
  std::unique_ptr<MachineModuleInfoWrapperPass> MIRMMIWP;

public:
  MIRParserHelper() = default;
  /// Parse a MIR file and return all MachineFunctions in it.
  SmallVector<MachineFunction *> parseMIRFile(StringRef Path, TargetMachine &TM,
                                              const Triple &Triple) {
    const DataLayout &DL = TM.createDataLayout();
    SMDiagnostic Err;
    // MIR files embed LLVM IR — the parser creates both the Module and the
    // MachineFunctions. We own MIRCtx/MIRModule for their lifetimes.
    MIRCtx = std::make_unique<LLVMContext>();
    auto Parser = createMIRParserFromFile(Path, Err, *MIRCtx);
    if (!Parser)
      reportFatalUsageError(Twine("Failed to create MIR parser: ") +
                            Err.getMessage());

    MIRModule = Parser->parseIRModule();
    if (!MIRModule)
      reportFatalUsageError("Failed to parse IR module from MIR file");
    MIRModule->setTargetTriple(Triple);
    MIRModule->setDataLayout(DL);

    // Use a fresh MMI backed by the MIR module's target machine.
    MIRMMIWP = std::make_unique<MachineModuleInfoWrapperPass>(&TM);
    MIRMMIWP->doInitialization(*MIRModule);
    MachineModuleInfo &MMI = MIRMMIWP->getMMI();

    if (Parser->parseMachineFunctions(*MIRModule, MMI))
      reportFatalUsageError("Failed to parse machine functions from MIR file");

    SmallVector<MachineFunction *> MFs;
    for (Function &F : *MIRModule)
      if (MachineFunction *MF = MMI.getMachineFunction(F))
        MFs.push_back(MF);
    return MFs;
  }
};

class AsmToMIRLiftDriver {

public:
  int run(int Argc, char **Argv) {
    InitLLVM X(Argc, Argv);

    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUAsmParser();
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUAsmPrinter();

    cl::HideUnrelatedOptions(getAsmToMIRLiftCategory());
    cl::ParseCommandLineOptions(Argc, Argv, "AMDGPU asm to MIR lifter\n");

    AsmToMIRLift AsmLift(MTriple, MCPU);
    SmallVector<MachineFunction *> MFs;

    MIRParserHelper MirParser;
    if (StringRef(InputFileName).ends_with(".mir")) {
      // We support .mir parsing for testing components like the memoperand
      // synth that don't rely on the initial asm to MIR lifting, but are MIR to
      // mIR transformations.
      MFs = MirParser.parseMIRFile(InputFileName, AsmLift.getTargetMachine(),
                                   AsmLift.getTriple());
      AsmLift.runMIRPasses(MFs);
    } else {
      MFs = AsmLift.run(InputFileName);
    }
    if (MFs.empty())
      reportFatalUsageError("Failed to parse assembly file!");

    // Print the MIR.
    for (MachineFunction *MF : MFs)
      MF->print(outs());
    return 0;
  }
};
} // namespace llvm

int main(int Argc, char **Argv) {
  llvm::AsmToMIRLiftDriver Driver;
  return Driver.run(Argc, Argv);
}
