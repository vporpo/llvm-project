; RUN: amdgpu-wait-sanitizer -mcpu=tahiti -print-ir=asm-after %s > %t.s ; amdgpu-wait-sanitizer -mcpu=tahiti -report-style=compiler-error %t.s 2>&1 | FileCheck %s --allow-empty

; CHECK-NOT: Missing waits

start:
  s_load_dwordx8 s[0:7], s[6:7], 0x0
  buffer_load_format_xyzw v[1:4], v0, s[0:3], 0 idxen
  v_mov_b32_e32 v0, s0
  s_endpgm
