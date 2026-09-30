set(LLVM_LINK_COMPONENTS
  AllTargetsAsmParsers
  AllTargetsCodeGens
  AllTargetsDescs
  AllTargetsInfos
  Analysis
  AMDGPUUtils
  CodeGen
  Core
  MC
  MCParser
  Support
  Target
  TargetParser
  )

include_directories(${LLVM_MAIN_SRC_DIR}/lib/Target/AMDGPU)
include_directories(${LLVM_BINARY_DIR}/lib/Target/AMDGPU)

add_llvm_library(AsmToMIRLift
  AsmToMIRLift.cpp
  MemOperandSynthesizer.cpp
  )
