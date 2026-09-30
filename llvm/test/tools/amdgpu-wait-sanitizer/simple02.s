; RUN: amdgpu-wait-sanitizer -mcpu=tahiti -report-style=compiler-error -wait-filter=correctness %s 2>&1 | FileCheck %s --allow-empty

  .amdhsa_code_object_version 6
  .globl	main
main:
  .amdhsa_kernel main
  .amdhsa_next_free_vgpr 0
  .amdhsa_next_free_sgpr 0
  .end_amdhsa_kernel
  s_load_dwordx8 s[0:7], s[6:7], 0x0
  s_mov_b32 s9, s12
  s_mov_b32 s8, s11
  s_waitcnt lgkmcnt(0)
  buffer_load_format_xyzw v[1:4], v0, s[0:3], 0 idxen
  buffer_load_format_xyzw v[4:7], v0, s[4:7], 0 idxen
  s_load_dword s0, s[8:9], 0x0
  s_waitcnt lgkmcnt(0)
  v_mov_b32_e32 v0, s0
  s_waitcnt vmcnt(1)
  exp pos0, v1, v2, v3, v0 done
  s_waitcnt vmcnt(0)
  exp param0, v4, v5, v6, v7
  s_endpgm
.Lfunc_end0:
  .size	main, .Lfunc_end0-main
  .section	.AMDGPU.csdata,"",@progbits
  .section	".note.GNU-stack","",@progbits
  .amd_amdgpu_isa "amdgcn----gfx600"

; CHECK-NOT: Missing waits

