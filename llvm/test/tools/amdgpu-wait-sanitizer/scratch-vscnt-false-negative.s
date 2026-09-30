; RUN: not amdgpu-wait-sanitizer -mtriple=amdgpu11.00-amd-amdhsa --enable-memory-waits -wait-filter=missing -report-style=compiler-error %s 2>&1 | FileCheck %s
;
; Verify that s_waitcnt_vscnt is detected between a volatile scratch store (dlc)
; and a subsequent volatile scratch load (glc dlc). MemOperandSynthesizer sets
; MOVolatile for scratch instructions with GLC/DLC, causing SIMemoryLegalizer
; to insert S_WAITCNT_VSCNT_soft after the volatile store.

	.amdhsa_code_object_version 6
	.amdhsa_kernel foo
		.amdhsa_next_free_vgpr 1
		.amdhsa_next_free_sgpr 1
	.end_amdhsa_kernel
	.text
	.globl	foo
	.type	foo,@function
foo:
	s_load_b32 s0, s[4:5], 0x0
	v_mov_b32_e32 v0, 42
	s_waitcnt lgkmcnt(0)
	scratch_store_b32 off, v0, s0 dlc
	scratch_load_b32 v0, off, s0 glc dlc
	s_waitcnt vmcnt(0)
	s_endpgm

; The sanitizer correctly detects both missing waits.
; CHECK:      :20:0 error: missing wait: {{.*}}s_waitcnt_vscnt null, 0x0
; CHECK-NEXT: :21:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0)
