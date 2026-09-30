; RUN: not amdgpu-wait-sanitizer -mtriple=amdgpu9.08-mesa-mesa3d --enable-memory-waits -report-style=compiler-error %s 2>&1 | FileCheck %s
;
; GWS (Global Wave Sync) instructions on GFX9+ require all counters to drain
; between consecutive operations. In the real pipeline, ISel calls
; bundleInstWithWaitcnt() which bundles each GWS with an S_WAITCNT 0.
; When si-insert-waitcnts then processes the second GWS, it sees the pre-existing
; S_WAITCNT 0 as OldWaitcntInstr and combines it with the required lgkmcnt wait
; to emit vmcnt(0) expcnt(0) lgkmcnt(0).
;
; The sanitizer reproduces this via WaitAnalyzer::insertWaitsEmittedByIsel(),
; called after snapshotting pre-existing waits but before running the pipeline.
; This test verifies all 6 GWS instruction variants get the all-zero wait.

	.text
	.globl	foo
	.type	foo,@function
foo:
	s_mov_b32 m0, 0
	s_nop 0
	ds_gws_init v0 gds
	ds_gws_sema_v gds
	ds_gws_sema_br v1 gds
	ds_gws_sema_p gds
	ds_gws_barrier v2 gds
	ds_gws_sema_release_all gds
	s_setpc_b64 s[30:31]

; Entry wait (non-entry function) + all-zero wait before each of 6 GWS instructions.
; CHECK:      :17:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
; CHECK-NEXT: :20:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
; CHECK-NEXT: :21:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
; CHECK-NEXT: :22:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
; CHECK-NEXT: :23:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
; CHECK-NEXT: :24:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
; CHECK-NEXT: :25:0 error: missing wait: {{.*}}s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
