; This test documents a crash in GlobalIdx.at() that occurs when
; si-insert-waitcnts erases a pre-existing s_waitcnt instruction.
;
; The crash sequence:
; 1. collectMissingWaits() snapshots the s_waitcnt vmcnt(0) into
;    PreExistingWaitToImmMap (using its MachineInstr* as key).
; 2. The pipeline runs. The legalizer (triggered by volatile scratch store
;    ordering) inserts S_WAITCNT_VSCNT_soft, causing si-insert-waitcnts to
;    determine the existing s_waitcnt vmcnt(0) is redundant and erase it.
; 3. The erased instruction is classified as Deleted in SortedMissingOrModWaits.
; 4. GlobalIdx is built from live MBB instructions — the erased one is absent.
; 5. sort() calls GlobalIdx.at(erased_MI) → assertion failure.
;
; The fix is to use GlobalIdx.find() instead of GlobalIdx.at() in the sort
; comparator, and exclude Deleted entries from sorting (their position is
; known from the original asm).
;
; The GlobalIdx.at() crash is fixed by filtering out Deleted entries whose
; MachineInstr was erased by the pipeline before building GlobalIdx.
; The DLC-volatile fix is now implemented, so the sanitizer correctly reports
; missing waits instead of crashing.

; RUN: not amdgpu-wait-sanitizer -mtriple=amdgpu11.00-amd-amdhsa --enable-memory-waits -report-style=compiler-error %s 2>&1 | FileCheck %s

	.amdhsa_code_object_version 6
	.amdhsa_kernel foo
		.amdhsa_next_free_vgpr 1
		.amdhsa_next_free_sgpr 1
	.end_amdhsa_kernel
	.text
	.globl	foo
	.type	foo,@function
foo:
	s_load_b32 s0, s[4:5], 0x0
	v_mov_b32_e32 v0, 42
	s_waitcnt lgkmcnt(0)
	scratch_store_b32 off, v0, s0 dlc
	scratch_load_b32 v0, off, s0 glc dlc
	s_waitcnt vmcnt(0)
	s_endpgm

; With the fix applied, no crash — missing waits are reported correctly.
; CHECK: error: missing wait:{{.*}}s_waitcnt vmcnt(0)
