; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026-present Steven Baumann
; https://github.com/SBNovaScript/nasm-learn-complex
;

; src/io/print.asm
; Print routines using Linux syscalls

bits 64
default rel

%include "constants.inc"

extern double_to_str

section .rodata
    align 8
    hundred_f:  dq 100.0
    msg_pct:    db "%"
    msg_pct_len equ 1

section .data
    newline_char: db 10

section .bss
    print_buf: resb 64

section .text
global print_string
global print_newline
global print_double
global print_uint64
global print_percent

; print_string(rdi: *str, rsi: len)
print_string:
    mov  rdx, rsi
    mov  rsi, rdi
    mov  eax, SYS_write
    mov  edi, STDOUT
    syscall
    ret

; print_newline()
print_newline:
    mov  eax, SYS_write
    mov  edi, STDOUT
    lea  rsi, [rel newline_char]
    mov  edx, 1
    syscall
    ret

; print_double(xmm0: double)
print_double:
    push rbp
    mov  rbp, rsp

    lea  rdi, [rel print_buf]
    call double_to_str

    mov  rdx, rax
    lea  rsi, [rel print_buf]
    mov  eax, SYS_write
    mov  edi, STDOUT
    syscall

    pop  rbp
    ret

; print_uint64(rdi: unsigned integer)
print_uint64:
    push    rbp
    mov     rbp, rsp
    sub     rsp, 32

    mov     rax, rdi
    lea     r8, [rbp - 1]
    xor     ecx, ecx

    test    rax, rax
    jnz     .pu_nonzero
    mov     byte [r8], '0'
    dec     r8
    inc     ecx
    jmp     .pu_print

.pu_nonzero:
.pu_loop:
    test    rax, rax
    jz      .pu_print
    xor     edx, edx
    mov     r9, 10
    div     r9
    add     dl, '0'
    mov     [r8], dl
    dec     r8
    inc     ecx
    jmp     .pu_loop

.pu_print:
    lea     rdi, [r8 + 1]
    mov     esi, ecx
    call    print_string

    add     rsp, 32
    pop     rbp
    ret

; print_percent(xmm0: value as fraction 0.0-1.0)
; Prints "XX.XX%" — multiplies by 100, prints as double, appends "%"
print_percent:
    push    rbp
    mov     rbp, rsp

    mulsd   xmm0, [rel hundred_f]
    call    print_double

    lea     rdi, [rel msg_pct]
    mov     esi, msg_pct_len
    call    print_string

    pop     rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
