; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx1200 %s 2>&1 | FileCheck %s
;
; FP atomics (fmin, fmax, fadd) are lowered with volatile semantics in AMDGPU
; IR rather than ordering semantics. MemOperandSynthesizer must NOT assign
; seq_cst to them — doing so causes SIMemoryLegalizer to insert spurious
; s_wait_storecnt fences that are not present in the golden.
; FP atomics should get volatile + NotAtomic instead.

	.text
	.globl	foo
	.type	foo,@function
foo:
	global_atomic_min_num_f32 v[0:1], v2, off
	s_endpgm

; CHECK-LABEL: bb.0:
; CHECK: GLOBAL_ATOMIC_FMIN{{.*}} :: (volatile load store syncscope("singlethread") (s32), addrspace 1)
; CHECK-NOT: seq_cst
