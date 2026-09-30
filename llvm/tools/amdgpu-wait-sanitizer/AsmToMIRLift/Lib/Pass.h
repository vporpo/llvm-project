//===- Pass.h - AsmToMIRLift pass -------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_AMDGPU_WAIT_SANITIZER_ASMTOMIRLIFT_PASS_H
#define LLVM_TOOLS_AMDGPU_WAIT_SANITIZER_ASMTOMIRLIFT_PASS_H

#include "llvm/ADT/StringRef.h"
#include "llvm/CodeGen/MachineFunction.h"

class AsmToMIRLiftPass {
  llvm::StringRef Name;

public:
  AsmToMIRLiftPass(llvm::StringRef Name) : Name(Name) {}
  virtual bool run(llvm::MachineFunction &MF) = 0;
  llvm::StringRef getName() const { return Name; }
};

#endif // LLVM_TOOLS_AMDGPU_WAIT_SANITIZER_ASMTOMIRLIFT_PASS_H
