//===- MemOperandSynthesizer.h - Synthesize MachineMemOperands --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Synthesizes MachineMemOperands for memory instructions that lack them.
// Uses opcode class and explicit register/immediate operands to reconstruct
// address space, byte offset, and access size.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_AMDGPU_WAIT_SANITIZER_ASMTOMIRLIFT_MEMOPERANDSYNTH_H
#define LLVM_TOOLS_AMDGPU_WAIT_SANITIZER_ASMTOMIRLIFT_MEMOPERANDSYNTH_H

#include "Pass.h"

namespace llvm {

class MachineFunction;

/// Machine function pass that synthesizes MachineMemOperands for memory
/// instructions that have none.
class MemOperandSynthesizer final : public AsmToMIRLiftPass {
public:
  MemOperandSynthesizer(StringRef PassName) : AsmToMIRLiftPass(PassName) {}
  bool run(MachineFunction &MF) override;
};

} // namespace llvm

#endif // LLVM_TOOLS_AMDGPU_WAIT_SANITIZER_ASMTOMIRLIFT_MEMOPERANDSYNTH_H
