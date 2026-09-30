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
  MIRParser
  Passes
  Support
  Target
  TargetParser
  )

include_directories(${LLVM_MAIN_SRC_DIR}/lib/Target/AMDGPU)
include_directories(${LLVM_BINARY_DIR}/lib/Target/AMDGPU)

add_subdirectory(AsmToMIRLift)

add_llvm_tool(amdgpu-wait-sanitizer
  amdgpu-wait-sanitizer.cpp
  WaitAnalyzer/WaitAnalyzer.cpp

  DEPENDS
  AsmToMIRLift
  )

target_link_libraries(amdgpu-wait-sanitizer PRIVATE AsmToMIRLift)
