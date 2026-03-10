; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026-present Steven Baumann
; https://github.com/SBNovaScript/nasm-learn-complex
;

; src/io/string.asm
; Double-to-ASCII conversion with 4 decimal places

bits 64
default rel

section .data
    align 8
    const_10000: dq 10000.0
    const_0:     dq 0.0

section .text
global double_to_str

; double_to_str(xmm0: double, rdi: *buf) -> rax: length
; Converts a double to decimal ASCII string with 4 decimal places.
double_to_str:
    push rbp
    mov  rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    sub  rsp, 32            ; local scratch space

    mov  r12, rdi           ; r12 = output buffer pointer
    xor  r13d, r13d         ; r13 = write offset into buffer

    ; ---- Handle sign ----
    movsd xmm1, [rel const_0]
    ucomisd xmm0, xmm1
    jae  .not_negative
    mov  byte [r12 + r13], '-'
    inc  r13
    movsd xmm1, xmm0
    xorpd xmm0, xmm0
    subsd xmm0, xmm1
.not_negative:

    ; ---- Extract integer part ----
    cvttsd2si rax, xmm0
    mov  r14, rax

    cvtsi2sd xmm1, rax
    subsd xmm0, xmm1       ; fractional part

    ; ---- Convert integer part to ASCII digits ----
    lea  rbx, [rsp]
    xor  ecx, ecx

    mov  rax, r14
    test rax, rax
    jnz  .int_digit_loop
    mov  byte [rbx], '0'
    inc  ecx
    jmp  .int_digits_done

.int_digit_loop:
    xor  edx, edx
    mov  r8, 10
    div  r8
    add  dl, '0'
    mov  byte [rbx + rcx], dl
    inc  ecx
    test rax, rax
    jnz  .int_digit_loop

.int_digits_done:
    mov  eax, ecx
    dec  eax
.copy_int_digits:
    mov  dl, byte [rbx + rax]
    mov  byte [r12 + r13], dl
    inc  r13
    dec  eax
    jns  .copy_int_digits

    ; ---- Write decimal point ----
    mov  byte [r12 + r13], '.'
    inc  r13

    ; ---- Fractional part: 4 decimal places ----
    mulsd xmm0, [rel const_10000]
    roundsd xmm0, xmm0, 0
    cvttsd2si rax, xmm0

    xor  edx, edx
    mov  r8, 1000
    div  r8
    add  al, '0'
    mov  byte [r12 + r13], al
    inc  r13

    mov  rax, rdx
    xor  edx, edx
    mov  r8, 100
    div  r8
    add  al, '0'
    mov  byte [r12 + r13], al
    inc  r13

    mov  rax, rdx
    xor  edx, edx
    mov  r8, 10
    div  r8
    add  al, '0'
    mov  byte [r12 + r13], al
    inc  r13

    add  dl, '0'
    mov  byte [r12 + r13], dl
    inc  r13

    mov  rax, r13

    add  rsp, 32
    pop  r14
    pop  r13
    pop  r12
    pop  rbx
    pop  rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
