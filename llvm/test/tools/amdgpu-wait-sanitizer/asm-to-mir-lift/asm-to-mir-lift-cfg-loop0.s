; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx700 %s 2>&1 | FileCheck %s

; CHECK-LABEL: bb.0:
; CHECK-NEXT: predecessors: %bb.0
; CHECK-NEXT: successors: %bb.0(0x40000000), %bb.1(0x40000000); %bb.0(50.00%), %bb.1(50.00%)
; CHECK-EMPTY:
; CHECK-NEXT:  $sgpr0 = S_MOV_B32 $sgpr0
; CHECK-NEXT:  S_CBRANCH_SCC1 %bb.0, implicit $scc
;
; CHECK-LABEL: bb.1:
; CHECK-NEXT: ; predecessors: %bb.0
; CHECK-EMPTY:
; CHECK-NEXT:  $sgpr1 = S_MOV_B32 $sgpr1
; CHECK-NEXT:  SI_RETURN_TO_EPILOG

        .text
        .globl  loop
loop:
        s_mov_b32 s0, s0
        s_cbranch_scc1 loop
exit:
        s_mov_b32 s1, s1
