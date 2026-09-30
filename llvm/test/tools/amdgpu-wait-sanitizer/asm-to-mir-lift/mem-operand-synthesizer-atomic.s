; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx700 %s 2>&1 | FileCheck %s
;
; Verify that MemOperandSynthesizerPass assigns seq_cst ordering to atomic
; instructions (e.g. DS cmpxchg). The original IR ordering is lost in assembly,
; so seq_cst is used as a conservative safe choice — the legalizer then inserts
; the required post-operation fence (S_WAITCNT_soft lgkmcnt(0)) after the atomic.
; Non-atomic DS instructions get NotAtomic ordering (no fence inserted).

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	; DS atomic compare-and-swap (mayLoad+mayStore) -> seq_cst ordering
	ds_cmpst_rtn_b32 v0, v1, v0, v2 offset:16
	; Non-atomic DS read -> NotAtomic ordering
	ds_read_b32 v3, v1
	; Plain DS store (mayStore only, not a true atomic RMW) -> NotAtomic ordering
	ds_write_b32 v1, v0
	s_setpc_b64 s[30:31]

; CHECK-LABEL: bb.0:
; CHECK:       DS_CMPST_RTN_B32{{.*}} :: (load store seq_cst (s32){{.*}}, addrspace 3)
; CHECK-NEXT:  $vgpr3 = DS_READ_B32{{.*}} :: (load {{.*}}(s32){{.*}}, addrspace 3)
; CHECK-NEXT:  DS_WRITE_B32{{.*}} :: (store {{.*}}(s32){{.*}}, addrspace 3)
; CHECK-NOT:   seq_cst
