; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx906 %s 2>&1 | FileCheck %s
;
; when the last instruction of one function is not a branch we must not add
; a fall-through successor edge to the first block of the next function.

	.text
	.globl	fn1
	.type	fn1,@function
fn1:
	s_endpgm

	.globl	fn2
	.type	fn2,@function
fn2:
	s_endpgm

; fn1's bb.0 must have no successors.
; CHECK-LABEL: # Machine code for function fn1:
; CHECK:       bb.0:
; CHECK-NOT:     successors:
; CHECK:       S_ENDPGM

; fn2's bb.0 must have no predecessors.
; CHECK-LABEL: # Machine code for function fn2:
; CHECK:       bb.0:
; CHECK-NOT:     ; predecessors:
; CHECK:       S_ENDPGM
