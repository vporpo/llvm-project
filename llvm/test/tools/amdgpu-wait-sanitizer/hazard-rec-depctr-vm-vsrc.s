; RUN: not amdgpu-wait-sanitizer -mtriple=amdgpu10.10 -wait-filter=missing -report-style=compiler-error %s 2>&1 | FileCheck %s
;
; Verify that the sanitizer emits s_waitcnt_depctr depctr_vm_vsrc(0) via the
; post-RA hazard recognizer pass. The VMEM->SALU write hazard on GFX10 requires
; a depctr before the SALU instruction that overwrites a register used as a
; VMEM source.

	.text
	.globl	foo
	.type	foo,@function
foo:
	buffer_load_dword v0, off, s[0:3], s4
	s_mov_b32 s0, 0
	s_waitcnt vmcnt(0)
	s_setpc_b64 s[30:31]

; CHECK: s_waitcnt_depctr depctr_vm_vsrc(0)
