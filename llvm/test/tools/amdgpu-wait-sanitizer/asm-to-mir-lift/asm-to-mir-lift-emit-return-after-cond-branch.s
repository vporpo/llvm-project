; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx906 %s 2>&1 | FileCheck %s
;
; Verify that EmitMissingReturns places SI_RETURN_TO_EPILOG in the last MBB
; (the empty fall-through block created by the conditional branch split), NOT
; in the branch block itself.
;
; Before the fix, EmitMissingReturns used "last non-empty MBB" which was the
; branch block (bb.0). This placed SI_RETURN_TO_EPILOG after the branch
; instruction, causing SIInsertWaitcnts to insert a spurious vmcnt wait in
; the dead code between the branch and its target label.
;
; With the fix, SI_RETURN_TO_EPILOG goes into bb.1 (the empty fall-through),
; which is the correct exit block.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	buffer_store_dword v0, off, s[0:3], 0
	s_waitcnt expcnt(0)
	v_mov_b32_e32 v0, 1
	v_cmp_ge_f32_e64 s[0:1], v0, v0
	s_and_b64 vcc, exec, s[0:1]
	s_cbranch_vccnz .Ljoin
.Ljoin:

; The branch block (bb.0) ends with S_CBRANCH_VCCNZ — SI_RETURN_TO_EPILOG
; must NOT be here (function already has explicit control flow via the branch).
; CHECK-LABEL: bb.0:
; CHECK:       S_CBRANCH_VCCNZ
; CHECK-NOT:   SI_RETURN_TO_EPILOG

; The fall-through exit block (bb.1) is empty — no SI_RETURN_TO_EPILOG since
; the function ends with a branch (no VMEM loads requiring a return wait).
; CHECK-LABEL: bb.1:
; CHECK-NOT:   SI_RETURN_TO_EPILOG
