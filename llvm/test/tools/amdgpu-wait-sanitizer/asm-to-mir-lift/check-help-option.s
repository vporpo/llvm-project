; RUN: amdgpu-asm-to-mir-lift --help 2>&1 | FileCheck %s

; CHECK: amdgpu-asm-to-mir-lift options:
; CHECK-DAG: --mcpu=
; CHECK-DAG: --mtriple=
; CHECK-DAG: --emit-missing-returns
; CHECK-DAG: --asm-to-mir-lift-synthesize-mem-ops

; Unrelated LLVM options should be hidden.
; CHECK-NOT: --debug
; CHECK-NOT: --view-dag-combine
