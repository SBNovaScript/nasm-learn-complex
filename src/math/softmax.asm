; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026-present Steven Baumann
; https://github.com/SBNovaScript/nasm-learn-complex
;

; src/math/softmax.asm
; Numerically stable softmax over N outputs
;
; softmax(rdi: *input, rsi: *output, rdx: count)
;
; Algorithm:
;   1. Find max(input[0..count-1])  — for numerical stability
;   2. For each i: output[i] = exp(input[i] - max)
;   3. sum = Σ output[i]
;   4. For each i: output[i] /= sum
;
; Non-leaf: calls exp_approx

bits 64
default rel

extern exp_approx

section .text
global softmax

softmax:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8              ; 6 pushes (48) + 8 = 56. Entry 8+56=64. 64%16==0.

    mov     r12, rdi            ; input ptr
    mov     r13, rsi            ; output ptr
    mov     r14, rdx            ; count

    ; --- Step 1: Find max ---
    movsd   xmm5, [r12]        ; max = input[0]
    mov     rcx, 1
.find_max:
    cmp     rcx, r14
    jge     .max_done
    movsd   xmm6, [r12 + rcx*8]
    maxsd   xmm5, xmm6
    inc     rcx
    jmp     .find_max
.max_done:
    ; xmm5 = max value (will be clobbered by calls, save to stack)
    movsd   [rbp-48], xmm5

    ; --- Step 2: Compute exp(input[i] - max) for each i ---
    xor     ebx, ebx            ; i = 0
.exp_loop:
    cmp     rbx, r14
    jge     .exp_done
    movsd   xmm0, [r12 + rbx*8]
    subsd   xmm0, [rbp-48]     ; input[i] - max
    call    exp_approx
    movsd   [r13 + rbx*8], xmm0
    inc     rbx
    jmp     .exp_loop
.exp_done:

    ; --- Step 3: Sum all exp values ---
    xorpd   xmm4, xmm4         ; sum = 0
    xor     ecx, ecx
.sum_loop:
    cmp     rcx, r14
    jge     .sum_done
    addsd   xmm4, [r13 + rcx*8]
    inc     rcx
    jmp     .sum_loop
.sum_done:

    ; --- Step 4: Divide each by sum ---
    xor     ecx, ecx
.div_loop:
    cmp     rcx, r14
    jge     .done
    movsd   xmm0, [r13 + rcx*8]
    divsd   xmm0, xmm4
    movsd   [r13 + rcx*8], xmm0
    inc     rcx
    jmp     .div_loop

.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
