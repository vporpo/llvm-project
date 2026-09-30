//===- amdgpu-wait-verifier.cpp - AMDGPU wait instruction verifier --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Checks the given asm for missing wait instructions and reports the line
// numbers where the waits are missing from.
//
// Uses LLVM's wait insertion pass for accurately determining the waits.
//
//===----------------------------------------------------------------------===//
//
// Usage
// -----
// $ amdgpu-wait-sanitizer [-mcpu=<TARGET>] [<options>] <ASM>
//
// For a complete list of options use --help
//
// - Exit code:
//   0 if no waits are needed.
//   1 if waits are needed and/or there was some error in asm parsing.
//
// Design
// ------
// - Parses asm into MIR (using the asm-to-mir-lift library).
// - Records the state of the MIR before modifying it.
// - Runs a local pipeline of AMDGPU passes, like SIInsertWaitcnts.
// - Checks the MIR difference and generates a report for the user.
//

#include "AsmToMIRLift/Lib/AsmToMIRLift.h"
#include "WaitAnalyzer/WaitAnalyzer.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/CodeGen/MIRParser/MIRParser.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include <fstream>

using namespace llvm;

static cl::OptionCategory WaitSanitizerCategory("amdgpu-wait-sanitizer options");

static cl::opt<std::string>
    InputFileName(cl::Positional, cl::desc("<input asm file>"), cl::init("-"),
                  cl::cat(WaitSanitizerCategory));

static cl::opt<std::string> MCPU("mcpu", cl::desc("Target CPU"), cl::init(""),
                                 cl::cat(WaitSanitizerCategory));
static cl::opt<std::string> MTriple("mtriple", cl::desc("Target Triple"),
                                    cl::init("amdgcn-amd-amdhsa"),
                                    cl::cat(WaitSanitizerCategory));

enum class PrintKind { None, MIRAfter, AsmAfter, MIRBefore };

static cl::opt<PrintKind> PrintIR(
    "print-ir", cl::desc("Output to print after wait insertion"),
    cl::values(clEnumValN(PrintKind::MIRAfter, "mir-after",
                          "Print MachineFunction after wait insertion"),
               clEnumValN(PrintKind::AsmAfter, "asm-after", "Print assembly"),
               clEnumValN(PrintKind::MIRBefore, "mir-before",
                          "Print MachineFunction before wait insertion")),
    cl::init(PrintKind::None), cl::cat(WaitSanitizerCategory));

static cl::opt<bool> EnableMemoryWaits(
    "enable-memory-waits",
    cl::desc("Inserts waits emitted by the memory legalizer. This "
             "may introduce unnecessary over-conservative waits."),
    cl::init(false), cl::cat(WaitSanitizerCategory));

static cl::opt<std::string>
    PassesPipeline("passes",
                   cl::desc("Custom pass pipeline to run for testing."),
                   cl::init(""), cl::cat(WaitSanitizerCategory));

enum class ReportStyle {
  CompilerError, ///> <filename>:<line>:0 error/warning: <message>
  Patch,         ///> A patch that can be applied to the input file
  Disable,       ///> Disable reporting.
};
static cl::opt<ReportStyle> ReportStyleFlag(
    "report-style", cl::desc("Select how missing waits get reported"),
    cl::values(
        clEnumValN(ReportStyle::Patch, "patch",
                   "A patch which can be applied to the assembly file directly "
                   "(default)"),
        clEnumValN(ReportStyle::CompilerError, "compiler-error",
                   "Looks like a compiler error <file>:<line>:<missing wait>"),
        clEnumValN(ReportStyle::Disable, "disable", "Disable report")),
    cl::init(ReportStyle::Patch), cl::cat(WaitSanitizerCategory));

class WaitSanitizer {
  /// The assembly-to-MIR lifter.
  AsmToMIRLift AsmLift;

  /// Owned LLVMContext, Module, and MMI when parsing MIR input (not used for asm).
  std::unique_ptr<LLVMContext> MIRCtx;
  std::unique_ptr<Module> MIRModule;
  std::unique_ptr<MachineModuleInfoWrapperPass> MIRMMIWP;

  // Per-function results accumulated before final reporting.
  struct WaitEntry {
    WaitAnalyzer::MissingOrModified Wait;
    // Wait needs to be inserted before this line.
    unsigned BeforeLineNum;
  };

  SmallVector<WaitEntry> AllWaits;
  unsigned TotalMissingOrModWaitsInModule = 0;
  unsigned CntReportLines = 0;

public:
  WaitSanitizer(StringRef Triple, StringRef CPU) : AsmLift(Triple, CPU) {}

  MachineModuleInfo &getMMI() {
    return MIRMMIWP ? MIRMMIWP->getMMI() : AsmLift.getMachineModuleInfo();
  }

  void analyze(MachineFunction *MF) {
    const GCNSubtarget &ST(MF->getSubtarget<GCNSubtarget>());
    const SIInstrInfo &TII(*ST.getInstrInfo());

    // If a custom pipeline was specified, run it and skip wait analysis.
    // This is used for lit-testing.
    if (!PassesPipeline.empty()) {
      runCustomPipeline(*MF, getMMI(), PassesPipeline);
      return;
    }

    // Analyze MF and collect any missing/modified waits.
    WaitAnalyzer WA(TII);
    SmallVector<WaitAnalyzer::MissingOrModified> MissingOrModWaits =
        WA.collectMissingWaits(*MF, getMMI(),
                               EnableMemoryWaits);
    TotalMissingOrModWaitsInModule += MissingOrModWaits.size();

    // Build a global instruction order index for deterministic sort.
    DenseMap<MachineInstr *, unsigned> GlobalIdx;
    unsigned Idx = 0;
    for (MachineBasicBlock &MBB : *MF) {
      for (MachineInstr &MI : MBB) {
        GlobalIdx[&MI] = Idx++;
      }
    }
    // Filter out Deleted entries whose MachineInstr was erased by the pipeline
    // — their pointer is no longer in GlobalIdx. They are excluded from sorting
    // since they don't need line-number lookup (reported as already deleted).
    SmallVector<WaitAnalyzer::MissingOrModified> SortedMissingOrModWaits;
    for (const auto &Entry : MissingOrModWaits) {
      if (Entry.Ty == WaitAnalyzer::WaitDiffTy::Deleted &&
          GlobalIdx.find(Entry.MI) == GlobalIdx.end())
        continue;
      SortedMissingOrModWaits.push_back(Entry);
    }
    sort(SortedMissingOrModWaits,
         [&GlobalIdx](const auto &First, const auto &Scond) {
           return GlobalIdx.at(First.MI) < GlobalIdx.at(Scond.MI);
         });

    for (const auto &MissingOrModified : SortedMissingOrModWaits) {
      auto [LineNum, BeforeOrAfter] = AsmLift.getOrigLineNum(MissingOrModified.MI);
      if (BeforeOrAfter == AsmToMIRLift::Where::Before)
        // We "insert-before" so we need the next line num.
        ++LineNum;
      AllWaits.push_back({MissingOrModified, LineNum});
    }
  }

  /// \returns the contents of line \p LineNum (1-based) of the input file.
  std::string getLineContents(unsigned LineNum) {
    // Open lazily on first call, after cl::ParseCommandLineOptions has run.
    static std::ifstream File;
    if (!File.is_open()) {
      File.open(InputFileName.getValue());
      assert(File.is_open() && "Failed to open input file");
    }
    File.clear();
    File.seekg(0);
    std::string Line;
    for (unsigned CurLine = 1; std::getline(File, Line); ++CurLine)
      if (CurLine == LineNum)
        return Line;
    llvm_unreachable("Line number out of range");
  }

  void generateCompilerErrorStyleReport(raw_string_ostream &ReportSS) {
    for (const auto [MissingOrModified, BeforeLineNum] : AllWaits) {
      unsigned AfterLine = BeforeLineNum - 1;
      MachineInstr *Wait = MissingOrModified.MI;
      WaitAnalyzer::WaitDiffTy Ty = MissingOrModified.Ty;
      ReportSS << InputFileName << ":" << AfterLine
               << ":0 ";
      switch (Ty) {
      case WaitAnalyzer::WaitDiffTy::Missing:
        ReportSS << "error: missing wait: ";
        break;
      case WaitAnalyzer::WaitDiffTy::ModifiedTighter:
        ReportSS << "error: modified-tighter wait: ";
        break;
      case WaitAnalyzer::WaitDiffTy::ModifiedRelaxed:
        ReportSS << "warning: modified-relaxed wait: ";
        break;
      case WaitAnalyzer::WaitDiffTy::Deleted:
        ReportSS << "warning: deleted wait: ";
        break;
      }
      AsmLift.printAsm(*Wait, ReportSS);
      ReportSS << "\n";
    }
  }

  void generatePatchStyleReport(raw_string_ostream &ReportSS) {
    for (const auto [MissingOrModified, LineNum] : AllWaits) {
      MachineInstr *Wait = MissingOrModified.MI;
      WaitAnalyzer::WaitDiffTy Ty = MissingOrModified.Ty;
      switch (Ty) {
      case WaitAnalyzer::WaitDiffTy::Missing: {
        unsigned AfterLine = LineNum - 1;
        ++CntReportLines;
        ReportSS << AfterLine << "a" << (AfterLine + CntReportLines) << "\n";
        ReportSS << "> ";
        AsmLift.printAsm(*Wait, ReportSS);
        ReportSS << "\n";
        break;
      }
      case WaitAnalyzer::WaitDiffTy::ModifiedTighter:
      case WaitAnalyzer::WaitDiffTy::ModifiedRelaxed:
        ReportSS << LineNum << "c" << (LineNum + CntReportLines) << "\n";
        ReportSS << "< " << getLineContents(LineNum) << "\n";
        ReportSS << "---\n";
        ReportSS << "> ";
        AsmLift.printAsm(*Wait, ReportSS);
        ReportSS << "\n";
        break;
      case WaitAnalyzer::WaitDiffTy::Deleted:
        ReportSS << LineNum << "d" << (LineNum + CntReportLines) << "\n";
        ReportSS << "< " << getLineContents(LineNum) << "\n";
        break;
      }
    }
  }

  /// Goes over the data collected by analyze() and prints reports.
  void generateReports() {
    std::string Str;
    raw_string_ostream ReportSS(Str);
    // TODO: This should be "Missing or modified waits"
    if (ReportStyleFlag == ReportStyle::CompilerError)
      ReportSS << "Missing or modified waits: " << TotalMissingOrModWaitsInModule << "\n";
    switch (ReportStyleFlag) {
    case ReportStyle::CompilerError:
      generateCompilerErrorStyleReport(ReportSS);
      break;
    case ReportStyle::Patch:
      generatePatchStyleReport(ReportSS);
      break;
    case ReportStyle::Disable:
      break;
    }

    errs() << ReportSS.str();
  }

  /// Parse a MIR file and return all MachineFunctions in it.
  SmallVector<MachineFunction *> parseMIRFile(StringRef Path) {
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
    MIRModule->setTargetTriple(AsmLift.getTriple());
    MIRModule->setDataLayout(AsmLift.getTargetMachine().createDataLayout());

    // Use a fresh MMI backed by the MIR module's target machine.
    MIRMMIWP = std::make_unique<MachineModuleInfoWrapperPass>(
        &AsmLift.getTargetMachine());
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

  /// \returns true if the input file requires no changes, false otherwise.
  /// This is the main entry point of the wait sanitizer.
  bool run(StringRef InputFile) {
    bool IsMIR = InputFile.ends_with(".mir");
    SmallVector<MachineFunction *> MFs =
        IsMIR ? parseMIRFile(InputFile) : AsmLift.run(InputFile);
    if (MFs.empty())
      reportFatalUsageError(IsMIR ? "Failed to parse MIR file"
                                  : "Failed to parse assembly file");

    for (MachineFunction *MF : MFs) {
      if (PrintIR == PrintKind::MIRBefore)
        MF->print(outs());

      // This is where the main work is done.
      analyze(MF);

      switch (PrintIR) {
      case PrintKind::MIRAfter:
        MF->print(outs());
        break;
      case PrintKind::MIRBefore:
      case PrintKind::AsmAfter:
      case PrintKind::None:
        break;
      }
    }

    if (PrintIR == PrintKind::AsmAfter) {
      std::string AsmStr;
      raw_string_ostream AsmSS(AsmStr);
      AsmLift.lowerToAsm(AsmSS);
      AsmSS.flush();
      outs() << AsmStr;
    }

    if (TotalMissingOrModWaitsInModule == 0)
      return true;

    // Reports are for asm input only.
    if (!IsMIR)
      generateReports();

    return false;
  }
};

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);

  LLVMInitializeAMDGPUTargetInfo();
  LLVMInitializeAMDGPUTargetMC();
  LLVMInitializeAMDGPUAsmParser();
  LLVMInitializeAMDGPUTarget();
  LLVMInitializeAMDGPUAsmPrinter();

  cl::HideUnrelatedOptions({&WaitSanitizerCategory, &getAsmToMIRLiftCategory(),
                            &getWaitAnalyzerCategory()});
  cl::ParseCommandLineOptions(argc, argv, "AMDGPU wait verifier\n");

  WaitSanitizer WSan(MTriple, MCPU);
  return WSan.run(InputFileName) ? 0 : 1;
}
