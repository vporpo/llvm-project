; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx1100 %s 2>&1 | FileCheck %s
;
; flat_load_d16_b16 writes the low 16 bits of v0, and flat_load_d16_hi_b16
; writes the high 16 bits. These are distinct sub-registers so there is no
; WAW (write-after-write) dependency — no wait is needed between them.
;
; AsmToMIRLift maps both to FLAT_LOAD_SHORT_D16/FLAT_LOAD_SHORT_D16_HI which
; write the full 32-bit $vgpr0 register. SIInsertWaitcnts then sees a WAW on
; $vgpr0 and inserts a spurious vmcnt wait between the two loads.
;
; This is a known limitation: d16 sub-register destinations cannot be
; reconstructed from assembly without opcode-specific handling.

	.text
	.globl	flat_d16_lo_hi_no_waw
	.type	flat_d16_lo_hi_no_waw,@function
flat_d16_lo_hi_no_waw:
	flat_load_d16_b16 v0, v[0:1]
	flat_load_d16_hi_b16 v0, v[2:3]
	s_setpc_b64 s[30:31]

	.globl	ds_d16_hi_vdstin_hi16
	.type	ds_d16_hi_vdstin_hi16,@function
ds_d16_hi_vdstin_hi16:
	flat_load_d16_b16 v0, v[0:1]
	ds_load_u16_d16_hi v0, v1
	s_setpc_b64 s[30:31]

; Flat d16 lo/hi loads are lifted to _lo16/_hi16 sub-register destinations.
; CHECK-LABEL: # Machine code for function flat_d16_lo_hi_no_waw:
; CHECK:      $vgpr0_lo16 = FLAT_LOAD_SHORT_D16_t16
; CHECK-NEXT: $vgpr0_hi16 = FLAT_LOAD_SHORT_D16_t16

; DS d16 HI: destination is _hi16 and the vdst_in tied operand is also _hi16.
; CHECK-LABEL: # Machine code for function ds_d16_hi_vdstin_hi16:
; CHECK:      $vgpr0_lo16 = FLAT_LOAD_SHORT_D16_t16
; CHECK-NEXT: $vgpr0_hi16 = DS_READ_U16_t16{{.*}}, $vgpr0_hi16(tied-def 0)
