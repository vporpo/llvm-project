; RUN: not amdgpu-wait-sanitizer -mtriple=amdgcn-amd-amdhsa -mcpu=gfx900 -report-style=compiler-error -wait-filter=correctness %s 2>&1 | FileCheck %s
;
; Verify that ;;#ASMSTART / ;;#ASMEND blocks are parsed as INLINEASM MachineInstrs
; so that register uses inside them create proper RAW dependencies. A buffer_load
; result used by an inline asm block must have a vmcnt wait inserted before the
; ;;#ASMSTART block, not at the return.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	buffer_load_dword v0, off, s[0:3], 0
	;;#ASMSTART
	; use v[0:31]
	;;#ASMEND
	s_setpc_b64 s[30:31]

; CHECK: Missing or modified waits: 1
; CHECK: inline_asm.s:13:0 error: missing wait: s_waitcnt vmcnt(0)
