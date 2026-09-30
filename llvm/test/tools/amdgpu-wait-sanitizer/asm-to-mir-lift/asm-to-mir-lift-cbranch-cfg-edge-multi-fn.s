; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx906 %s 2>&1 | FileCheck %s
;
; Regression test for a bug where LabelToMBB was cleared by startNewFunction()
; before addMBBSuccessors() ran, causing the conditional branch target edge to
; be missing from the first function's CFG.
;
; With 2+ functions, parsing fn2 clears LabelToMBB. If addMBBSuccessors() then
; tries to resolve fn1's S_CBRANCH_EXECZ -> .Ljoin, it finds nothing and the
; bb.0 -> bb.2 (join) edge is never added.
;
; Verify that bb.0 lists BOTH bb.1 (fall-through) AND bb.2 (branch target)
; as successors, and that bb.2 lists BOTH bb.0 and bb.1 as predecessors.

	.text
	.globl	fn1
	.type	fn1,@function
fn1:
	s_load_dword s0, s[4:5], 0x0
	s_cbranch_execz .Ljoin
; %bb.1:
	s_load_dword s1, s[4:5], 0x4
.Ljoin:
	s_add_u32 s2, s0, 1
	s_setpc_b64 s[30:31]

	.globl	fn2
	.type	fn2,@function
fn2:
	s_endpgm

; CHECK-LABEL: bb.0:
; CHECK-NEXT:   successors: %bb.2{{.*}}, %bb.1{{.*}}
;
; CHECK-LABEL: bb.1:
; CHECK-NEXT:   predecessors: %bb.0
; CHECK-NEXT:   successors: %bb.2
;
; CHECK-LABEL: bb.2:
; CHECK-NEXT:   predecessors: %bb.1, %bb.0

