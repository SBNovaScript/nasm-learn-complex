; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026-present Steven Baumann
; https://github.com/SBNovaScript/nasm-learn-complex
;

; src/nn/update.asm
; SGD weight update + batch gradient helpers

bits 64
default rel

section .text
global update_weights
global zero_buffer
global scale_buffer

; update_weights(rdi: *weights, rsi: *gradients, rdx: count, xmm0: learning_rate)
;   w[i] -= lr * grad[i]
; Leaf function.
update_weights:
    test  rdx, rdx
    jz    .uw_done

    xor   ecx, ecx
.uw_loop:
    movsd xmm1, [rsi + rcx*8]
    mulsd xmm1, xmm0
    movsd xmm2, [rdi + rcx*8]
    subsd xmm2, xmm1
    movsd [rdi + rcx*8], xmm2
    inc   rcx
    cmp   rcx, rdx
    jl    .uw_loop

.uw_done:
    ret

; zero_buffer(rdi: *buf, rsi: count)
;   Sets count doubles to 0.0
; Leaf function.
zero_buffer:
    xorpd xmm0, xmm0
    xor   ecx, ecx
    test  rsi, rsi
    jz    .zb_done

.zb_loop:
    movsd [rdi + rcx*8], xmm0
    inc   rcx
    cmp   rcx, rsi
    jl    .zb_loop

.zb_done:
    ret

; scale_buffer(rdi: *buf, rsi: count, xmm0: scale)
;   Multiplies each of count doubles by scale.
; Leaf function.
scale_buffer:
    xor   ecx, ecx
    test  rsi, rsi
    jz    .sb_done

.sb_loop:
    movsd xmm1, [rdi + rcx*8]
    mulsd xmm1, xmm0
    movsd [rdi + rcx*8], xmm1
    inc   rcx
    cmp   rcx, rsi
    jl    .sb_loop

.sb_done:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
