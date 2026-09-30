; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx700 -asm-to-mir-lift-connect-indirect-br=true  %s 2>&1 | FileCheck %s --check-prefix=CONNECT
; RUN: amdgpu-asm-to-mir-lift -mtriple=amdgcn -mcpu=gfx700 -asm-to-mir-lift-connect-indirect-br=false %s 2>&1 | FileCheck %s --check-prefix=NOCONNECT

; Check that indirect branches get connected to unreachable blocks.

; CONNECT-LABEL: bb.1:
; CONNECT-NEXT:  predecessors: %bb.0

; NOCONNECT-LABEL: bb.1:
; NOCONNECT-NOT:   predecessors

	.text
	.globl	foo
foo:
        s_setpc_b64 s[4:5]

unreachable:
	s_endpgm
        
