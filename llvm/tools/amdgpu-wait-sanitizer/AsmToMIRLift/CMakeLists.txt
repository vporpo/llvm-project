add_subdirectory(Lib)

add_llvm_tool(amdgpu-asm-to-mir-lift
  amdgpu-asm-to-mir-lift.cpp

  DEPENDS
  AsmToMIRLift
  )

target_link_libraries(amdgpu-asm-to-mir-lift PRIVATE AsmToMIRLift)
