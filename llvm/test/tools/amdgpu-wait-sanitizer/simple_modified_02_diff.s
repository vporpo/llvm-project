; RUN: not amdgpu-wait-sanitizer -mcpu=tahiti --report-style=patch %s 2>&1 | FileCheck %s

  .amdhsa_code_object_version 6
  .globl start
start:
  .amdhsa_kernel start
  .amdhsa_next_free_vgpr 0
  .amdhsa_next_free_sgpr 0
  .end_amdhsa_kernel
  s_load_dwordx8 s[0:7], s[6:7], 0x0
  s_waitcnt lgkmcnt(1)       
  buffer_load_format_xyzw v[1:4], v0, s[0:3], 0 idxen

  s_load_dwordx8 s[0:7], s[6:7], 0x0
  s_waitcnt lgkmcnt(1)       
  buffer_load_format_xyzw v[1:4], v0, s[0:3], 0 idxen

  s_load_dwordx8 s[0:7], s[6:7], 0x0
  buffer_load_format_xyzw v[1:4], v0, s[0:3], 0 idxen

  s_load_dwordx8 s[0:7], s[6:7], 0x0
  s_waitcnt lgkmcnt(1)       
  buffer_load_format_xyzw v[1:4], v0, s[0:3], 0 idxen

  v_mov_b32_e32 v0, s0
  s_endpgm

; CHECK-LABEL: 11c11
; CHECK-NEXT: <   s_waitcnt lgkmcnt(1)       
; CHECK-NEXT: ---
; CHECK-NEXT: >   s_waitcnt lgkmcnt(0)
; CHECK-NEXT: 15c15
; CHECK-NEXT: <   s_waitcnt lgkmcnt(1)       
; CHECK-NEXT: ---
; CHECK-NEXT: >   s_waitcnt lgkmcnt(0)
; CHECK-NEXT: 18a19
; CHECK-NEXT: >   s_waitcnt lgkmcnt(0)
; CHECK-NEXT: 22c23
; CHECK-NEXT: <   s_waitcnt lgkmcnt(1)       
; CHECK-NEXT: ---
; CHECK-NEXT: >   s_waitcnt lgkmcnt(0)
