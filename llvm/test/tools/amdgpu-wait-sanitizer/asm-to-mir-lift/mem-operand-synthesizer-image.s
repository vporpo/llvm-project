; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx1100 %s 2>&1 | FileCheck %s
;
; Verify that MemOperandSynthesizerPass synthesizes MachineMemOperands for
; non-atomic image instructions (samples, loads) that lack them.
; - Non-atomic image without GLC -> addrspace 1, no volatile
; - Non-atomic image with GLC    -> addrspace 1, volatile
; Image atomics are excluded and keep the conservative no-MMO behavior.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	; Non-atomic image sample (no glc) -> non-volatile load
	image_sample v[0:3], [v4, v5], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
	; Non-atomic image sample with glc -> volatile load
	image_sample v[0:3], [v4, v5], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D glc
	s_setpc_b64 s[30:31]

; CHECK-LABEL: bb.0:
; CHECK:       IMAGE_SAMPLE{{.*}} :: (load syncscope("singlethread") (s128), align 4, addrspace 1)
; CHECK-NEXT:  IMAGE_SAMPLE{{.*}} :: (volatile load syncscope("singlethread") (s128), align 4, addrspace 1)
