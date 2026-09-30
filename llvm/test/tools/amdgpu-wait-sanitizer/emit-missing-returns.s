; RUN: not amdgpu-wait-sanitizer -mtriple=amdgcn -mcpu=gfx906 -report-style=compiler-error %s 2>&1 | FileCheck %s
; RUN: amdgpu-wait-sanitizer -mtriple=amdgcn -mcpu=gfx906 -report-style=compiler-error -emit-missing-returns=false %s 2>&1 | FileCheck %s --check-prefix=DISABLED --allow-empty
;
; Verify that -emit-missing-returns (default: true) synthesizes SI_RETURN_TO_EPILOG
; for functions with no explicit return terminator in the assembly (e.g. shader
; entry functions such as VS/PS/GS that return implicitly). Without it,
; SIInsertWaitcnts has no return instruction to anchor the final wait against
; and the missing vmcnt wait before the implicit shader exit goes undetected.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	buffer_load_dword v0, off, s[0:3], 0

; With -emit-missing-returns (default): missing wait before implicit return detected.
; CHECK: Missing or modified waits: 1
; CHECK: emit-missing-returns.s:15:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0)

; With -emit-missing-returns=false: no SI_RETURN_TO_EPILOG synthesized, wait not detected.
; DISABLED-NOT: Missing waits
