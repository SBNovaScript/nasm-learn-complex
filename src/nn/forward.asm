; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026-present Steven Baumann
; https://github.com/SBNovaScript/nasm-learn-complex
;

; src/nn/forward.asm
; Dense layer forward pass — sigmoid and linear variants
;
; forward_sigmoid: dot + bias + sigmoid (for hidden layer)
; forward_linear:  dot + bias only (for output layer pre-softmax)

bits 64
default rel

extern dot_product
extern sigmoid

section .text
global forward_sigmoid
global forward_linear

; ============================================================
; forward_sigmoid(rdi: *input, rsi: *weights, rdx: *biases,
;                 rcx: *output, r8: in_count, r9: out_count)
;
; For each output neuron j in [0, out_count):
;   output[j] = sigmoid(dot(input, weights[j*in_count..], in_count) + biases[j])
; ============================================================
forward_sigmoid:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24             ; 6 pushes (48) + 24 = 72. 8+72=80. 80%16==0.

    mov     r12, rdi            ; input ptr
    mov     r13, rsi            ; weights ptr
    mov     r14, rdx            ; biases ptr
    mov     r15, rcx            ; output ptr
    mov     [rbp-48], r8        ; in_count
    mov     [rbp-56], r9        ; out_count
    xor     ebx, ebx            ; j = 0

.fs_neuron_loop:
    cmp     rbx, [rbp-56]
    jge     .fs_done

    ; dot_product(input, &weights[j * in_count], in_count)
    mov     rdi, r12
    mov     rax, rbx
    imul    rax, [rbp-48]       ; j * in_count
    lea     rsi, [r13 + rax*8]
    mov     rdx, [rbp-48]
    call    dot_product

    addsd   xmm0, [r14 + rbx*8] ; + bias[j]
    call    sigmoid

    movsd   [r15 + rbx*8], xmm0
    inc     rbx
    jmp     .fs_neuron_loop

.fs_done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ============================================================
; forward_linear(rdi: *input, rsi: *weights, rdx: *biases,
;                rcx: *output, r8: in_count, r9: out_count)
;
; For each output neuron j in [0, out_count):
;   output[j] = dot(input, weights[j*in_count..], in_count) + biases[j]
; No activation — raw values for softmax input.
; ============================================================
forward_linear:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     r12, rdi            ; input ptr
    mov     r13, rsi            ; weights ptr
    mov     r14, rdx            ; biases ptr
    mov     r15, rcx            ; output ptr
    mov     [rbp-48], r8        ; in_count
    mov     [rbp-56], r9        ; out_count
    xor     ebx, ebx

.fl_neuron_loop:
    cmp     rbx, [rbp-56]
    jge     .fl_done

    mov     rdi, r12
    mov     rax, rbx
    imul    rax, [rbp-48]
    lea     rsi, [r13 + rax*8]
    mov     rdx, [rbp-48]
    call    dot_product

    addsd   xmm0, [r14 + rbx*8]
    movsd   [r15 + rbx*8], xmm0  ; store raw (no activation)
    inc     rbx
    jmp     .fl_neuron_loop

.fl_done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
