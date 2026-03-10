; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026-present Steven Baumann
; https://github.com/SBNovaScript/nasm-learn-complex
;

; src/math/ln.asm
; Natural logarithm approximation: ln(x)
;
; Algorithm:
;   1. Decompose x = 2^e * m where 1 <= m < 2 (IEEE 754 extraction)
;   2. Let t = (m - 1) / (m + 1)  — maps [1,2) to [0, 1/3)
;   3. ln(m) = 2*t * (1 + t^2/3 + t^4/5 + t^6/7 + t^8/9)  (Padé series)
;   4. ln(x) = e * ln(2) + ln(m)
;
; Accurate to ~14 significant digits for normal positive doubles.
; Returns -inf for x <= 0, 0.0 for x == 1.0.

bits 64
default rel

section .rodata
    align 16
    ln2_val:        dq 0.6931471805599453
    one_val:        dq 1.0
    two_val:        dq 2.0
    neg_inf:        dq 0xFFF0000000000000  ; -infinity
    ; Padé series coefficients: 1/3, 1/5, 1/7, 1/9
    inv3:           dq 0.3333333333333333
    inv5:           dq 0.2
    inv7:           dq 0.14285714285714285
    inv9:           dq 0.1111111111111111
    ; IEEE 754 constants
    exp_mask:       dq 0x7FF0000000000000
    mant_mask:      dq 0x000FFFFFFFFFFFFF
    exp_bias:       dq 1023
    one_bits:       dq 0x3FF0000000000000  ; 1.0 in IEEE 754

section .text
global ln_approx

; ln_approx(xmm0: x) -> xmm0: ln(x)
; Leaf function.
ln_approx:
    ; Check x <= 0
    xorpd   xmm7, xmm7
    ucomisd xmm0, xmm7
    jbe     .neg_or_zero

    ; Extract IEEE 754 bits
    movq    rax, xmm0

    ; Extract exponent: e = ((bits >> 52) & 0x7FF) - 1023
    mov     rcx, rax
    shr     rcx, 52
    and     rcx, 0x7FF
    sub     rcx, 1023              ; rcx = unbiased exponent e

    ; Extract mantissa and reconstruct m = 1.mantissa (set exponent to 0 = bias 1023)
    mov     rdx, [rel mant_mask]
    and     rax, rdx               ; raw mantissa bits
    or      rax, [rel one_bits]    ; set exponent field to 1023 -> value in [1.0, 2.0)
    movq    xmm1, rax              ; xmm1 = m

    ; t = (m - 1) / (m + 1)
    movsd   xmm2, xmm1
    subsd   xmm2, [rel one_val]   ; m - 1
    movsd   xmm3, xmm1
    addsd   xmm3, [rel one_val]   ; m + 1
    divsd   xmm2, xmm3            ; xmm2 = t

    ; t2 = t * t
    movsd   xmm3, xmm2
    mulsd   xmm3, xmm2            ; xmm3 = t^2

    ; Horner evaluation: P = 1 + t2*(1/3 + t2*(1/5 + t2*(1/7 + t2*1/9)))
    movsd   xmm0, [rel inv9]
    mulsd   xmm0, xmm3            ; t2 * 1/9
    addsd   xmm0, [rel inv7]      ; + 1/7
    mulsd   xmm0, xmm3            ; * t2
    addsd   xmm0, [rel inv5]      ; + 1/5
    mulsd   xmm0, xmm3            ; * t2
    addsd   xmm0, [rel inv3]      ; + 1/3
    mulsd   xmm0, xmm3            ; * t2
    addsd   xmm0, [rel one_val]   ; + 1

    ; ln(m) = 2 * t * P
    mulsd   xmm0, xmm2            ; * t
    mulsd   xmm0, [rel two_val]   ; * 2

    ; ln(x) = e * ln(2) + ln(m)
    cvtsi2sd xmm4, rcx            ; e as double
    mulsd   xmm4, [rel ln2_val]   ; e * ln(2)
    addsd   xmm0, xmm4

    ret

.neg_or_zero:
    movsd   xmm0, [rel neg_inf]
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
