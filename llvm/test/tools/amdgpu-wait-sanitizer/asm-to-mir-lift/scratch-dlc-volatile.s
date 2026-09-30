; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx1100 %s 2>&1 | FileCheck %s
;
; On GFX11+, scratch instructions use DLC (Device Level Coherent) to indicate
; volatile semantics, analogous to GLC on MUBUF/FLATGlobal.
; MemOperandSynthesizer should set MOVolatile for scratch DLC stores so
; SIMemoryLegalizer can insert the required S_WAITCNT_VSCNT_soft fence.
;
; Currently DLC is NOT handled for scratch — both instructions get NotAtomic
; without MOVolatile. This is a known limitation.

	.text
	.globl	foo
	.type	foo,@function
foo:
	scratch_store_b32 off, v0, s0 dlc
	scratch_load_b32 v0, off, s0 glc dlc
	s_setpc_b64 s[30:31]

; CHECK-LABEL: bb.0:
; With the fix, scratch GLC/DLC sets MOVolatile. The volatile flag alone
; (NotAtomic ordering) triggers SIMemoryLegalizer's volatile path which
; inserts S_WAITCNT_VSCNT_soft after the store.
; CHECK: SCRATCH_STORE{{.*}} :: (volatile store syncscope("singlethread") (s32), addrspace 5)
; CHECK: SCRATCH_LOAD{{.*}} :: (volatile load syncscope("singlethread") (s32), addrspace 5)
