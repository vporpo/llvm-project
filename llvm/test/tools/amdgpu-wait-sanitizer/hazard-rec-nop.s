; RUN: not amdgpu-wait-sanitizer -mtriple=amdgcn -mcpu=gfx906 -wait-filter=missing -report-style=compiler-error %s 2>&1 | FileCheck %s
;
; On GFX9, a VALU instruction that writes an SGPR followed by a VMEM
; instruction that reads the same SGPR requires an s_nop 4.

	.text
	.globl	foo
	.type	foo,@function
foo:
	v_readfirstlane_b32 s0, v0
	buffer_load_dword v1, off, s[0:3], s0
	s_waitcnt vmcnt(0)
	s_setpc_b64 s[30:31]

; CHECK: s_nop 4
