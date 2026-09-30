; RUN: not amdgpu-wait-sanitizer -mcpu=tahiti -report-style=compiler-error %s 2>&1 | FileCheck %s

; Two kernels in the same file. Each has a missing wait.

  .amdhsa_code_object_version 6
  .globl fn1
fn1:
  .amdhsa_kernel fn1
  .amdhsa_next_free_vgpr 0
  .amdhsa_next_free_sgpr 0
  .end_amdhsa_kernel
  buffer_load_format_xyzw v[1:4], v0, s[0:3], 0 idxen
  v_mov_b32_e32 v0, v1
  s_endpgm

  .globl fn2
fn2:
  .amdhsa_kernel fn2
  .amdhsa_next_free_vgpr 0
  .amdhsa_next_free_sgpr 0
  .end_amdhsa_kernel
  buffer_load_format_xyzw v[1:4], v0, s[0:3], 0 idxen
  v_mov_b32_e32 v0, v1
  s_endpgm

; CHECK: Missing or modified waits: 2
; CHECK: simple03_multiple_fns.s:12:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0)
; CHECK: simple03_multiple_fns.s:22:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0)
