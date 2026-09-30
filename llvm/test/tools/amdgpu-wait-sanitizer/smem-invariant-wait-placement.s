; RUN: not amdgpu-wait-sanitizer -mtriple=amdgpu6.00 -report-style=compiler-error %s 2>&1 | FileCheck %s
;
; Verify that setting MOInvariant on SMEM MMOs prevents a false lgkmcnt before
; an unrelated VMEM store. The lgkmcnt must be placed before the first actual
; register use of the SMEM result (s_cmp_lg_u32), not before the store.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_load_dword s0, s[4:5], 0x0
	buffer_store_dword v0, off, s[8:11], 0 ; No wait before this
	s_cmp_lg_u32 s0, 0                     ; Wait should be before this
	s_setpc_b64 s[30:31]

; CHECK-NOT: :11:0 error: missing wait:
; CHECK:     :12:0 error: missing wait:
