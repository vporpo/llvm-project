; RUN: amdgpu-wait-sanitizer --help 2>&1 | FileCheck %s

; CHECK-DAG: amdgpu-wait-sanitizer options:
; CHECK-DAG: amdgpu-wait-analyzer options:
; CHECK-DAG: amdgpu-asm-to-mir-lift options:

; CHECK-DAG: --mcpu=
; CHECK-DAG: --mtriple=
; CHECK-DAG: --print-ir=
; CHECK-DAG: --report-style=
; CHECK-DAG: --wait-filter=
; CHECK-DAG: --run-hazard-rec
; CHECK-DAG: --emit-missing-returns
; CHECK-DAG: --asm-to-mir-lift-synthesize-mem-ops

; Unrelated LLVM options should be hidden.
; CHECK-NOT: --debug
; CHECK-NOT: --view-dag-combine
