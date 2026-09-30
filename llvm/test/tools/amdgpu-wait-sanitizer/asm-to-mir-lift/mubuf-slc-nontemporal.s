; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx803 %s 2>&1 | FileCheck %s
;
; buffer_load with glc=1 slc=1 (cpol=3): GLC indicates volatile semantics,
; SLC (bit 1) indicates nontemporal semantics. MemOperandSynthesizer currently
; only checks GLC for MOVolatile but misses SLC for MONonTemporal.
; Without MONonTemporal, SIMemoryLegalizer uses the volatile path instead of
; the nontemporal path, missing the s_waitcnt expcnt(0) fence that nontemporal
; VMEM loads require.

	.text
	.globl	foo
	.type	foo,@function
foo:
	; glc slc = cpol=3: volatile + nontemporal
	buffer_load_dword v0, v0, s[0:3], s4 offen glc slc
	; plain glc = cpol=1: volatile only
	buffer_load_dword v1, v1, s[0:3], s4 offen glc
	s_setpc_b64 s[30:31]

; CHECK-LABEL: bb.0:
; glc slc (cpol=3): volatile + nontemporal.
; CHECK: BUFFER_LOAD_DWORD_OFFEN{{.*}}, 3,{{.*}} :: (volatile non-temporal load syncscope("singlethread") (s32), addrspace 1)
; plain glc (cpol=1): volatile only.
; CHECK: BUFFER_LOAD_DWORD_OFFEN{{.*}}, 1,{{.*}} :: (volatile load syncscope("singlethread") (s32), addrspace 1)
