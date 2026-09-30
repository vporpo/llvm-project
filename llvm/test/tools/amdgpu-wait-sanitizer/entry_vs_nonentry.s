; RUN: not amdgpu-wait-sanitizer -mcpu=gfx1200 -report-style=compiler-error %s 2>&1 | FileCheck %s

; A kernel declared with .amdhsa_kernel is an entry function: hardware state
; is clean at entry, so no entry-block waits are inserted.
;
; A function without .amdhsa_kernel is a non-entry callable: the tool inserts
; conservative entry-block waits (one per counter) via tryInsertWaitsAtEntryBlock
; to cover any in-flight operations from the caller.

	.amdhsa_code_object_version 6
	.text

	.globl my_kernel
	.amdhsa_kernel my_kernel
		.amdhsa_next_free_vgpr 2
		.amdhsa_next_free_sgpr 0
	.end_amdhsa_kernel
my_kernel:
  global_load_b32 v0, v[0:1], off
  v_add_f32_e32 v1, v0, v0       ; uses v0: needs s_wait_loadcnt 0
  s_endpgm

	.globl my_callee
my_callee:
  global_load_b32 v0, v[0:1], off
  v_add_f32_e32 v1, v0, v0       ; uses v0: needs s_wait_loadcnt 0
  s_endpgm

; Kernel: only the load->use wait is missing.
; CHECK: Missing or modified waits: 7
; CHECK: entry_vs_nonentry.s:{{[0-9]+}}:0 error: missing wait:{{.*}}s_wait_loadcnt 0x0

; Callee: entry-block waits (one per counter) + load->use wait.
; CHECK: entry_vs_nonentry.s:{{[0-9]+}}:0 error: missing wait:{{.*}}s_wait_loadcnt_dscnt 0x0
; CHECK: entry_vs_nonentry.s:{{[0-9]+}}:0 error: missing wait:{{.*}}s_wait_expcnt 0x0
; CHECK: entry_vs_nonentry.s:{{[0-9]+}}:0 error: missing wait:{{.*}}s_wait_samplecnt 0x0
; CHECK: entry_vs_nonentry.s:{{[0-9]+}}:0 error: missing wait:{{.*}}s_wait_bvhcnt 0x0
; CHECK: entry_vs_nonentry.s:{{[0-9]+}}:0 error: missing wait:{{.*}}s_wait_kmcnt 0x0
; CHECK: entry_vs_nonentry.s:{{[0-9]+}}:0 error: missing wait:{{.*}}s_wait_loadcnt 0x0
