; RUN: not amdgpu-wait-sanitizer -mcpu=gfx950 -report-style=compiler-error -wait-filter=correctness %s 2>&1 | FileCheck %s
;
; Verify that multiple conditional branches in the same MBB all have their
; targets added as successors, so that the wait insertion pass visits all
; reachable blocks via RPOT. Without the fix, only the last branch's target
; would be resolved and label_mid / label_end would be missed.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	ds_read_b128 v[0:3], v4
	s_cmp_eq_u32 s0, 1
	s_cbranch_scc1 label_end
	s_cmp_le_u32 s0, 2
	s_cbranch_scc1 label_mid
	s_nop 0
	s_nop 0
label_mid:
	v_add_f32_e32 v0, v0, v1
	s_endpgm
label_end:
	v_add_f32_e32 v0, v2, v3
	s_endpgm

; CHECK: Missing or modified waits: 2
; CHECK: multi_cbranch_same_mbb.s:20:0 error: missing wait: {{.*}}s_waitcnt lgkmcnt(0)
; CHECK: multi_cbranch_same_mbb.s:23:0 error: missing wait: {{.*}}s_waitcnt lgkmcnt(0)
