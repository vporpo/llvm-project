; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx700 %s 2>&1 | FileCheck %s
;
; Verify that EmitMissingReturns does NOT add SI_RETURN_TO_EPILOG to a function
; whose last non-empty block ends with a conditional branch. Such functions
; already have explicit control flow to their exit point via the branch —
; SI_RETURN_TO_EPILOG is only needed for functions with no explicit exit.
;
; Without the fix, SI_RETURN_TO_EPILOG was added to the fall-through block
; after the conditional branch.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	buffer_store_dword v0, off, s[0:3], 0
	s_waitcnt expcnt(0)
	v_cmp_ge_f32_e64 s[0:1], v0, v0
	s_and_b64 vcc, exec, s[0:1]
	s_cbranch_vccnz .Lend
.Lend:

; Verify MIR: function ends with conditional branch -> no SI_RETURN_TO_EPILOG.
; CHECK-LABEL: bb.0:
; CHECK:       S_CBRANCH_VCCNZ
; CHECK-NOT:   SI_RETURN_TO_EPILOG
; CHECK-LABEL: bb.1:
; CHECK-NOT:   SI_RETURN_TO_EPILOG

