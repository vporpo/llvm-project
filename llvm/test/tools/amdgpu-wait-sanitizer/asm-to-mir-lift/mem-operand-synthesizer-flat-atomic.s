; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx906 %s 2>&1 | FileCheck %s
;
; Verify that MemOperandSynthesizerPass assigns seq_cst + system scope to
; FLATGlobal atomic RMW/cmpxchg instructions. Without seq_cst, SIMemoryLegalizer
; would not insert the required pre/post vmcnt fences around the atomic, causing
; the waits that bracket buffer_wbl2/buffer_invl2 to go missing.

	.text
	.globl	foo
	.type	foo,@function
foo:
	global_atomic_swap v0, v[0:1], v2, off glc
	global_atomic_cmpswap v0, v[0:1], v[2:3], off glc
	global_atomic_add v0, v[0:1], v2, off glc
	global_atomic_sub v0, v[0:1], v2, off glc
	global_atomic_and v0, v[0:1], v2, off glc
	global_atomic_or v0, v[0:1], v2, off glc
	global_atomic_xor v0, v[0:1], v2, off glc
	global_atomic_inc v0, v[0:1], v2, off glc
	global_atomic_dec v0, v[0:1], v2, off glc
	global_atomic_smin v0, v[0:1], v2, off glc
	global_atomic_umin v0, v[0:1], v2, off glc
	global_atomic_smax v0, v[0:1], v2, off glc
	global_atomic_umax v0, v[0:1], v2, off glc
	s_setpc_b64 s[30:31]

; CHECK-LABEL: bb.0:
; CHECK: GLOBAL_ATOMIC_SWAP_RTN{{.*}}    :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_CMPSWAP_RTN{{.*}} :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_ADD_RTN{{.*}}     :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_SUB_RTN{{.*}}     :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_AND_RTN{{.*}}     :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_OR_RTN{{.*}}      :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_XOR_RTN{{.*}}     :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_INC_RTN{{.*}}     :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_DEC_RTN{{.*}}     :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_SMIN_RTN{{.*}}    :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_UMIN_RTN{{.*}}    :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_SMAX_RTN{{.*}}    :: (volatile load store seq_cst (s32), addrspace 1)
; CHECK: GLOBAL_ATOMIC_UMAX_RTN{{.*}}    :: (volatile load store seq_cst (s32), addrspace 1)
