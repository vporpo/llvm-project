; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx700 %s 2>&1 | FileCheck %s
;
; Verify that a conditional branch causes AsmToMIRLift to split the current
; MBB so that the fall-through if-body gets its own block. The result must
; be 3 MBBs:
;   bb.0: branch block  - two successors (fall-through and branch target)
;   bb.1: if-body block - one successor (join)
;   bb.2: join block    - two predecessors (bb.0 branch path, bb.1 fall-through)
; This structure lets SIInsertWaitcnts correctly compute the bracket state at
; the join via dataflow, detecting the missing lgkmcnt wait on the branch path.

	.text
	.globl	test
	.type	test,@function
test:
	s_cbranch_scc1 .Ljoin
	s_mov_b32 s1, s1
.Ljoin:
	s_mov_b32 s2, s2
	s_setpc_b64 s[30:31]

; CHECK-LABEL: bb.0:
; CHECK-NEXT:   successors: %bb.2{{.*}}, %bb.1{{.*}}
; CHECK-EMPTY:
; CHECK-NEXT:   S_CBRANCH_SCC1

; CHECK-LABEL: bb.1:
; CHECK-NEXT:   predecessors: %bb.0
; CHECK-NEXT:   successors: %bb.2
; CHECK-EMPTY:
; CHECK-NEXT:   $sgpr1 = S_MOV_B32 $sgpr1

; CHECK-LABEL: bb.2:
; CHECK-NEXT:   predecessors: %bb.1, %bb.0
; CHECK-EMPTY:
; CHECK-NEXT:   $sgpr2 = S_MOV_B32 $sgpr2
; CHECK-NEXT:   S_SETPC_B64_return $sgpr30_sgpr31
