; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx700 %s 2>&1 | FileCheck %s

; Handle the case where there is no entry label.

        .text
        .globl  test
        .type   test,@function

        s_nop 0
        s_endpgm

; CHECK-LABEL: amdgpu_fn