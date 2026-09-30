; RUN: not amdgpu-wait-sanitizer -mcpu=gfx950 -report-style=compiler-error %s 2>&1 | FileCheck %s
; s_setpc_b64 is an indirect branch. Make sure label_bb1 is reachable.

        .text
	.globl	label_ASM_Start
	.type	label_ASM_Start,@function
label_ASM_Start:
        s_branch label_bb0
   
label_bb0:
	s_setpc_b64 s[60:61]

label_bb1:
        ds_read_b128 v[112:115], v11
       	v_cvt_pk_bf16_f32 v14, v112, v113
        s_endpgm        

; CHECK: Missing or modified waits: 2
; CHECK: 7:0 error: missing wait: 	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
; CHECK: 14:0 error: missing wait: 	s_waitcnt lgkmcnt(0)
