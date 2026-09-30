; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx90a %s 2>&1 | FileCheck %s
;
; image_atomic_swap with glc=1 on GFX90A: GLC provides hardware ordering,
; so the synthetic MMO should be volatile (not seq_cst). MemOperandSynthesizer
; currently returns AS=-1 for image atomics (excluded from getAddressSpaceFromOpcode),
; so no MMO is synthesized at all — the instruction falls through without any flags.

	.text
	.globl	foo
	.type	foo,@function
foo:
	image_atomic_swap a0, v0, s[0:7] dmask:0x1 unorm glc
	s_endpgm

; CHECK-LABEL: bb.0:
; GLC=1: volatile load store, no seq_cst ordering.
; CHECK: IMAGE_ATOMIC_SWAP_V1_V1_gfx90a{{.*}} :: (volatile load store syncscope("singlethread") (s32), addrspace 1)
; CHECK-NOT: seq_cst
