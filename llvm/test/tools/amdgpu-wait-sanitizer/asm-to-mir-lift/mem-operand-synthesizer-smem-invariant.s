; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx600 %s 2>&1 | FileCheck %s
;
; SMEM (scalar memory) loads access constant/kernarg memory (addrspace 4),
; which is read-only. MemOperandSynthesizer must set MOInvariant on these MMOs
; so SIInsertWaitcnts skips them in SLoadAddresses WAR hazard tracking.
; Without MOInvariant, anonymous null-pointer MMOs cause a false alias match
; between any SMEM load and any VMEM store, inserting a spurious lgkmcnt
; before the store rather than before the actual first use of the SGPR result.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_load_dword s0, s[4:5], 0x0
	buffer_store_dword v0, off, s[0:3], 0
	s_cmp_lg_u32 s0, 0
	s_setpc_b64 s[30:31]

; CHECK: S_LOAD_DWORD_IMM{{.*}} :: (invariant load{{.*}}, addrspace 4)
; CHECK: BUFFER_STORE_DWORD_OFFSET{{.*}} :: (store{{.*}}, addrspace 1)
