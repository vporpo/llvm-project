; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx906 %s 2>&1 | FileCheck %s
;
; Barrier instructions (e.g. s_endpgm) must not generate a fall-through
; successor edge to the next label. Without this fix, s_endpgm would add a
; false CFG edge to the following block, creating a spurious loop when that
; block later branches back through the endpgm block.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_cbranch_scc1 .LBB0_2
.LBB0_1:
	s_endpgm
.LBB0_2:
	v_mov_b32_e32 v0, 0
	s_endpgm

; CHECK-LABEL: bb.0:
; bb.0 branches to both bb.1 (fall-through) and bb.2 (branch target).
; CHECK-NEXT:  successors: %bb.2{{.*}}, %bb.1

; CHECK-LABEL: bb.1:
; bb.1 ends with s_endpgm — must have NO successor.
; CHECK-NEXT:  ; predecessors: %bb.0
; CHECK-NOT:   successors:
; CHECK:       S_ENDPGM

; CHECK-LABEL: bb.2:
; bb.2's only predecessor is bb.0 (the branch), NOT bb.1.
; CHECK-NEXT:  ; predecessors: %bb.0
; CHECK-NOT:   %bb.1
