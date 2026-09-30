; RUN: amdgpu-wait-sanitizer -mtriple=amdgcn -mcpu=gfx90a %s --enable-memory-waits -report-style=compiler-error 2>&1 | FileCheck %s --allow-empty
;
; image_atomic_swap with glc=1 on GFX90A: GLC provides hardware ordering via
; vmcnt tracking in SIInsertWaitcnts — no legalizer fences needed. The MMO
; is synthesized as volatile (not seq_cst), so no spurious vmcnt(0) fences
; are inserted by the legalizer.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	image_atomic_swap a0, v0, s[0:7] dmask:0x1 unorm glc
	s_endpgm

; CHECK-NOT: Missing waits
; CHECK-NOT: error:
