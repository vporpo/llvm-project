; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx803 %s 2>&1 | FileCheck %s
;
; DS READ2/WRITE2 instructions with two offsets. MemOperandSynthesizer uses
; getMemOperandsWithOffsetWidth which only returns a width when the two offsets
; are consecutive (offset1 == offset0 + 1). With non-consecutive offsets the
; call returns false and no MMO is synthesized, leaving the instruction
; without memory operand metadata.

	.text
	.globl	foo
	.type	foo,@function
foo:
	; Consecutive offsets (offset1 == offset0+1): MMO is synthesized.
	ds_read2_b32 v[0:1], v2 offset0:7 offset1:8
	; Non-consecutive offsets: no MMO synthesized.
	ds_read2_b32 v[0:1], v2 offset0:7 offset1:27
	s_setpc_b64 s[30:31]

; Both get an MMO: consecutive offsets get a precise size, non-consecutive
; get unknown-size but still addrspace 3 so SIInsertWaitcnts has correct info.
; CHECK-LABEL: bb.0:
; CHECK:      DS_READ2_B32{{.*}}7, 8{{.*}} :: (load syncscope("singlethread") (s64){{.*}}addrspace 3)
; CHECK:      DS_READ2_B32{{.*}}7, 27{{.*}} :: (load syncscope("singlethread") unknown-size{{.*}}addrspace 3)
