; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026-present Steven Baumann
; https://github.com/SBNovaScript/nasm-learn-complex
;

; src/timing/clock.asm
; Wall-clock timing module using clock_gettime(CLOCK_MONOTONIC).
; Provides start/stop/elapsed timing and formatted output.

bits 64
default rel

%include "constants.inc"

extern print_string
extern print_double
extern print_newline
extern print_uint64

global timer_start
global timer_stop
global timer_get_elapsed_ns
global timer_print_elapsed

section .rodata
    align 8
    ns_per_sec:     dq 1000000000
    ns_to_s_div:    dq 1000000000.0
    ns_to_ms_div:   dq 1000000.0

    msg_timing:     db 10, "--- Timing ---", 10
    msg_timing_len  equ $ - msg_timing
    msg_total:      db "Total training: "
    msg_total_len   equ $ - msg_total
    msg_avg_epoch:  db "Average epoch:  "
    msg_avg_epoch_len equ $ - msg_avg_epoch
    msg_s:          db " s"
    msg_s_len       equ $ - msg_s

section .bss
    ts_start:       resq 2
    ts_stop:        resq 2
    elapsed_ns:     resq 1

section .text

; timer_start()
timer_start:
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [rel ts_start]
    syscall
    ret

; timer_stop()
; Computes elapsed nanoseconds, stores in elapsed_ns.
timer_stop:
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [rel ts_stop]
    syscall

    mov     rax, [rel ts_stop]
    sub     rax, [rel ts_start]
    imul    rax, [rel ns_per_sec]
    mov     rcx, [rel ts_stop + 8]
    sub     rcx, [rel ts_start + 8]
    add     rax, rcx
    mov     [rel elapsed_ns], rax
    ret

; timer_get_elapsed_ns() -> rax: nanoseconds
timer_get_elapsed_ns:
    mov     rax, [rel elapsed_ns]
    ret

; timer_print_elapsed(rdi: total_ns, rsi: num_epochs)
; Prints total training time and average epoch time.
timer_print_elapsed:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    sub     rsp, 16             ; 4 pushes = 32. 8+32+16=56, but we need even.
                                ; Actually: entry 8, push rbp 16, push rbx 24, push r12 32
                                ; sub 16 -> 48. 8+48=56... need 8 more.
                                ; Let's recalc: entry RSP%16==8.
                                ; push rbp: RSP%16==0
                                ; push rbx: RSP%16==8
                                ; push r12: RSP%16==0
                                ; sub rsp,16: RSP%16==0. Aligned.

    mov     rbx, rdi            ; total_ns
    mov     r12, rsi            ; num_epochs

    lea     rdi, [rel msg_timing]
    mov     esi, msg_timing_len
    call    print_string

    ; --- Total training time ---
    lea     rdi, [rel msg_total]
    mov     esi, msg_total_len
    call    print_string

    cvtsi2sd xmm0, rbx
    divsd   xmm0, [rel ns_to_s_div]
    call    print_double

    lea     rdi, [rel msg_s]
    mov     esi, msg_s_len
    call    print_string
    call    print_newline

    ; --- Average epoch time ---
    lea     rdi, [rel msg_avg_epoch]
    mov     esi, msg_avg_epoch_len
    call    print_string

    cvtsi2sd xmm0, rbx
    cvtsi2sd xmm1, r12
    divsd   xmm0, xmm1
    divsd   xmm0, [rel ns_to_s_div]
    call    print_double

    lea     rdi, [rel msg_s]
    mov     esi, msg_s_len
    call    print_string
    call    print_newline

    add     rsp, 16
    pop     r12
    pop     rbx
    pop     rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
