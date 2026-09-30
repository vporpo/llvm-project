; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx700 %s 2>&1 | FileCheck %s

        .text
        .globl  test
        .type   test,@function
test:
        s_cbranch_scc1 .Left
        s_branch .Right
.Left:
        s_mov_b32 s0, s0
        s_branch .Common
.Right:
        s_mov_b32 s1, s1
        s_branch .Common
.Common:
        s_branch .Right

; CHECK-LABEL: bb.0:
; CHECK-NEXT: successors: %bb.1(0x40000000), %bb.2(0x40000000)
; CHECK-EMPTY:
; CHECK-NEXT:  S_CBRANCH_SCC1 %bb.1, implicit $scc
; CHECK-NEXT:  S_BRANCH %bb.2

; CHECK-LABEL: bb.1:
; CHECK-NEXT: predecessors: %bb.0
; CHECK-NEXT: successors: %bb.3(0x80000000); %bb.3(100.00%)
; CHECK-EMPTY:
; CHECK-NEXT:  $sgpr0 = S_MOV_B32 $sgpr0
; CHECK-NEXT:  S_BRANCH %bb.3

; CHECK-LABEL: bb.2:
; CHECK-NEXT: predecessors: %bb.0, %bb.3
; CHECK-NEXT: successors: %bb.3(0x80000000); %bb.3(100.00%)
; CHECK-EMPTY:
; CHECK-NEXT:   $sgpr1 = S_MOV_B32 $sgpr1
; CHECK-NEXT:   S_BRANCH %bb.3

; CHECK-LABEL: bb.3:
; CHECK-NEXT: predecessors: %bb.1, %bb.2
; CHECK-NEXT:  successors: %bb.2(0x80000000); %bb.2(100.00%)
; CHECK-EMPTY:
; CHECK-NEXT:  S_BRANCH %bb.2
