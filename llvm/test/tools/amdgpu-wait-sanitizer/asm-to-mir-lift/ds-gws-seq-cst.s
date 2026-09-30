; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx908 %s 2>&1 | FileCheck %s
;
; GWS instructions no longer use seq_cst ordering in MemOperandSynthesizer.
; The required all-zero wait between consecutive GWS ops is now handled by
; WaitAnalyzer::insertWaitsEmittedByIsel() which bundles each GWS with
; S_WAITCNT 0, mirroring ISel's bundleInstWithWaitcnt().
; GWS instructions get NotAtomic ordering (addrspace 3) so SIMemoryLegalizer
; does not insert conflicting fences.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_mov_b32 m0, 0
	s_nop 0
	ds_gws_init v0 gds
	ds_gws_init v1 gds
	s_endpgm

; CHECK-LABEL: bb.0:
; CHECK: DS_GWS_INIT{{.*}} :: (store syncscope("singlethread"){{.*}}addrspace 3)
; CHECK: DS_GWS_INIT{{.*}} :: (store syncscope("singlethread"){{.*}}addrspace 3)
