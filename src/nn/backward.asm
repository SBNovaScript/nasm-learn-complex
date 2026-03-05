; src/nn/backward.asm
; Backpropagation gradient computation for MNIST network
;
; backward_output_softmax: computes output layer gradients
;   For softmax + cross-entropy, delta[i] = softmax_out[i] - target[i]
;   Gradients ACCUMULATE into buffers (caller zeros per batch).
;
; backward_hidden_sigmoid: computes hidden layer gradients
;   Backpropagates through sigmoid activation.
;   Gradients ACCUMULATE into buffers.

bits 64
default rel

extern sigmoid_deriv

section .text
global backward_output_softmax
global backward_hidden_sigmoid

; ============================================================
; backward_output_softmax(rdi: *softmax_out, rsi: *target_onehot,
;                          rdx: *hidden_out, rcx: *grad_w,
;                          r8: *grad_b, r9: hidden_size)
;   [rbp+16]: output_size
;
; delta[i] = softmax_out[i] - target[i]  for i in [0, output_size)
; grad_b[i] += delta[i]
; grad_w[j * output_size + i] += hidden_out[j] * delta[i]
;   for j in [0, hidden_size), i in [0, output_size)
;
; Weight matrix layout: row j (hidden neuron j) has output_size entries.
; This matches forward_linear where weights[j*in_count + i] connects
; input j to output i.
; Wait - we need to be careful about the layout.
; forward_linear computes: output[i] = sum_j(input[j] * weights[i*in_count + j]) + bias[i]
; So weights is indexed as weights[i * in_count + j] where i=output neuron, j=input neuron.
; Therefore: grad_w[i * hidden_size + j] += delta[i] * hidden_out[j]
; ============================================================
backward_output_softmax:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24             ; 6 pushes (48) + 24 = 72. 8+72=80. 80%16==0.

    mov     r12, rdi            ; softmax_out
    mov     r13, rsi            ; target_onehot
    mov     r14, rdx            ; hidden_out
    mov     r15, rcx            ; grad_w
    mov     [rbp-48], r8        ; grad_b
    mov     [rbp-56], r9        ; hidden_size
    mov     rax, [rbp+16]       ; output_size (stack arg)
    mov     [rbp-64], rax

    ; --- Compute deltas and accumulate bias gradients ---
    ; delta[i] = softmax_out[i] - target[i], stored temporarily in softmax_out
    ; (We modify softmax_out in place as scratch — caller doesn't need it after backward)
    ; Actually, let's not modify the input. Use the output buffer area on stack.
    ; Better: just compute delta on the fly in the weight gradient loop.

    ; First pass: accumulate bias gradients
    mov     rbx, [rbp-48]      ; grad_b ptr
    xor     ecx, ecx            ; i = 0
.bos_bias_loop:
    cmp     rcx, [rbp-64]      ; i < output_size?
    jge     .bos_bias_done
    movsd   xmm0, [r12 + rcx*8]   ; softmax_out[i]
    subsd   xmm0, [r13 + rcx*8]   ; - target[i] = delta[i]
    addsd   xmm0, [rbx + rcx*8]   ; += existing grad_b[i]
    movsd   [rbx + rcx*8], xmm0
    inc     rcx
    jmp     .bos_bias_loop
.bos_bias_done:

    ; Second pass: accumulate weight gradients
    ; grad_w[i * hidden_size + j] += delta[i] * hidden_out[j]
    xor     ecx, ecx            ; i = 0 (output neuron)
.bos_w_outer:
    cmp     rcx, [rbp-64]
    jge     .bos_done

    ; Compute delta[i] again
    movsd   xmm2, [r12 + rcx*8]
    subsd   xmm2, [r13 + rcx*8]   ; xmm2 = delta[i]

    ; Weight row offset: i * hidden_size
    mov     rax, rcx
    imul    rax, [rbp-56]       ; i * hidden_size
    lea     rdi, [r15 + rax*8]  ; &grad_w[i * hidden_size]

    xor     edx, edx            ; j = 0 (hidden neuron)
.bos_w_inner:
    cmp     rdx, [rbp-56]
    jge     .bos_w_inner_done
    movsd   xmm0, [r14 + rdx*8]   ; hidden_out[j]
    mulsd   xmm0, xmm2             ; * delta[i]
    addsd   xmm0, [rdi + rdx*8]   ; += existing grad_w
    movsd   [rdi + rdx*8], xmm0
    inc     rdx
    jmp     .bos_w_inner
.bos_w_inner_done:
    inc     rcx
    jmp     .bos_w_outer

.bos_done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ============================================================
; backward_hidden_sigmoid(rdi: *hidden_out, rsi: *input, rdx: *delta_out,
;                          rcx: *w_output, r8: *grad_w, r9: *grad_b)
;   [rbp+16]: input_size
;   [rbp+24]: hidden_size
;   [rbp+32]: output_size
;
; For each hidden neuron j in [0, hidden_size):
;   propagated = sum_i(delta_out[i] * w_output[i * hidden_size + j])
;   delta_j = propagated * sigmoid_deriv(hidden_out[j])
;   grad_b[j] += delta_j
;   For each input k in [0, input_size):
;     grad_w[k * hidden_size + j] += delta_j * input[k]
;
; Note: delta_out here is the output layer delta (softmax_out - target).
; We compute it as softmax_out[i] - target[i] again, BUT actually the caller
; should pass the precomputed delta. Let's expect it as a 10-element buffer.
;
; Actually, for simplicity, we receive pointers to softmax_out and target
; and compute delta on the fly. But the signature says delta_out — let's
; keep it simple and pass the already-computed delta.
;
; REVISED: delta_out is a pointer to OUTPUT_SIZE deltas (softmax_out[i] - target[i]).
; The caller computes these before calling backward_hidden.
; ============================================================
backward_hidden_sigmoid:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56             ; 6 pushes (48) + 56 = 104. 8+104=112. 112%16==0.
                                ; Safe locals: [rbp-48] through [rbp-96]

    mov     r12, rdi            ; hidden_out
    mov     r13, rsi            ; input
    mov     [rbp-48], rdx       ; delta_out (OUTPUT_SIZE deltas)
    mov     [rbp-56], rcx       ; w_output
    mov     r14, r8             ; grad_w_hid
    mov     r15, r9             ; grad_b_hid
    mov     rax, [rbp+16]       ; input_size
    mov     [rbp-64], rax
    mov     rax, [rbp+24]       ; hidden_size
    mov     [rbp-72], rax
    mov     rax, [rbp+32]       ; output_size
    mov     [rbp-80], rax

    ; For each hidden neuron j
    xor     ebx, ebx            ; j = 0
.bhs_hidden_loop:
    cmp     rbx, [rbp-72]       ; j < hidden_size?
    jge     .bhs_done

    ; --- Compute propagated error ---
    ; propagated = sum_i(delta_out[i] * w_output[i * hidden_size + j])
    xorpd   xmm3, xmm3         ; propagated = 0
    xor     ecx, ecx            ; i = 0
.bhs_prop_loop:
    cmp     rcx, [rbp-80]       ; i < output_size?
    jge     .bhs_prop_done

    mov     rax, [rbp-48]       ; delta_out ptr
    movsd   xmm0, [rax + rcx*8]  ; delta_out[i]

    ; w_output[i * hidden_size + j]
    mov     rax, rcx
    imul    rax, [rbp-72]       ; i * hidden_size
    add     rax, rbx            ; + j
    mov     rdx, [rbp-56]       ; w_output ptr
    movsd   xmm1, [rdx + rax*8]
    mulsd   xmm0, xmm1         ; delta_out[i] * w_output[i*hs+j]
    addsd   xmm3, xmm0         ; propagated += ...

    inc     rcx
    jmp     .bhs_prop_loop
.bhs_prop_done:

    ; Save propagated error
    movsd   [rbp-88], xmm3

    ; --- Compute sigmoid derivative ---
    movsd   xmm0, [r12 + rbx*8]  ; hidden_out[j]
    call    sigmoid_deriv          ; xmm0 = s*(1-s)

    ; delta_j = propagated * sigmoid_deriv
    mulsd   xmm0, [rbp-88]

    ; grad_b[j] += delta_j
    movsd   xmm1, [r15 + rbx*8]
    addsd   xmm1, xmm0
    movsd   [r15 + rbx*8], xmm1

    ; Save delta_j for weight gradient computation
    movsd   [rbp-88], xmm0

    ; --- Accumulate weight gradients ---
    ; grad_w[j * input_size + k] += delta_j * input[k]
    ; (matches forward_sigmoid layout: weights[j * in_count + k])
    xor     ecx, ecx            ; k = 0
.bhs_wgrad_loop:
    cmp     rcx, [rbp-64]       ; k < input_size?
    jge     .bhs_wgrad_done

    movsd   xmm0, [rbp-88]     ; delta_j
    movsd   xmm1, [r13 + rcx*8]  ; input[k]
    mulsd   xmm0, xmm1         ; delta_j * input[k]

    ; grad_w[j * input_size + k]
    mov     rax, rbx
    imul    rax, [rbp-64]       ; j * input_size
    add     rax, rcx            ; + k
    addsd   xmm0, [r14 + rax*8]
    movsd   [r14 + rax*8], xmm0

    inc     rcx
    jmp     .bhs_wgrad_loop
.bhs_wgrad_done:

    inc     rbx
    jmp     .bhs_hidden_loop

.bhs_done:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
