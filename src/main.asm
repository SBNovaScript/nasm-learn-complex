; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026-present Steven Baumann
; https://github.com/SBNovaScript/nasm-learn-complex
;

; src/main.asm
; NASM Learn Complex — MNIST Digit Recognition
; Trains a 784-32-10 neural network with sigmoid hidden layer,
; softmax output, cross-entropy loss, and mini-batch SGD.
;
; Register usage in training loops (callee-saved):
;   r12 = epoch counter
;   r13 = batch start index / sample index
;   r14 = pointer scratch
;   r15 = various counters
;   rbx = inner loop counter

bits 64
default rel

%include "constants.inc"

; External module functions
extern forward_sigmoid
extern forward_linear
extern backward_output_softmax
extern backward_hidden_sigmoid
extern update_weights
extern zero_buffer
extern scale_buffer
extern softmax
extern ln_approx
extern print_string
extern print_newline
extern print_double
extern print_uint64
extern print_percent
extern load_train_images
extern load_train_labels
extern load_test_images
extern load_test_labels
extern timer_start
extern timer_stop
extern timer_get_elapsed_ns
extern timer_print_elapsed

; ============================================================
; Read-only data
; ============================================================
section .rodata
    align 8
    learning_rate:  dq 0.1
    inv_batch:      dq 0.03125          ; 1.0 / 32
    half_f:         dq 0.5
    neg_one_f:      dq -1.0
    one_f:          dq 1.0

    ; Xavier init scale factors
    ; hidden: sqrt(6 / (784 + 32)) = sqrt(0.00664) ≈ 0.0815
    xavier_hidden:  dq 0.0815
    ; output: sqrt(6 / (32 + 10)) = sqrt(0.1429) ≈ 0.378
    xavier_output:  dq 0.378

    msg_title:      db "=== NASM Learn Complex — MNIST ===", 10
    msg_title_len   equ $ - msg_title
    msg_train:      db "Training 784-32-10 network...", 10
    msg_train_len   equ $ - msg_train
    msg_epoch:      db "Epoch "
    msg_epoch_len   equ $ - msg_epoch
    msg_slash:      db "/"
    msg_slash_len   equ $ - msg_slash
    msg_loss:       db " | Loss: "
    msg_loss_len    equ $ - msg_loss
    msg_acc:        db " | Accuracy: "
    msg_acc_len     equ $ - msg_acc
    msg_results:    db 10, "--- Test Results ---", 10
    msg_results_len equ $ - msg_results
    msg_overall:    db "Overall accuracy: "
    msg_overall_len equ $ - msg_overall
    msg_lparen:     db " ("
    msg_lparen_len  equ $ - msg_lparen
    msg_rparen:     db ")"
    msg_rparen_len  equ $ - msg_rparen
    msg_of:         db "/"
    msg_of_len      equ $ - msg_of
    msg_perdigit:   db 10, "Per-digit accuracy:", 10
    msg_perdigit_len equ $ - msg_perdigit
    msg_space2:     db "  "
    msg_space2_len  equ $ - msg_space2
    msg_colon:      db ": "
    msg_colon_len   equ $ - msg_colon
    msg_err_load:   db "Error loading MNIST data. Run scripts/download_mnist.sh first.", 10
    msg_err_load_len equ $ - msg_err_load

    ; Number of batches per epoch
    num_batches:    dq 1875             ; 60000 / 32

    weights_path:   db "data/weights.bin", 0
    msg_saving:     db "Saving weights..."
    msg_saving_len  equ $ - msg_saving
    msg_saved:      db " done.", 10
    msg_saved_len   equ $ - msg_saved

; ============================================================
; Uninitialized data
; ============================================================
section .bss
    ; --- Network parameters ---
    w_hidden:       resq W_HIDDEN_COUNT     ; 784*32 = 25088
    b_hidden:       resq HIDDEN_SIZE        ; 32
    w_output:       resq W_OUTPUT_COUNT     ; 32*10 = 320
    b_output:       resq OUTPUT_SIZE        ; 10

    ; --- Activation scratch (per-sample) ---
    hidden_out:     resq HIDDEN_SIZE        ; 32
    raw_output:     resq OUTPUT_SIZE        ; 10 (pre-softmax)
    softmax_out:    resq OUTPUT_SIZE        ; 10 (post-softmax)

    ; --- Gradient accumulators (accumulated over batch) ---
    grad_w_hid:     resq W_HIDDEN_COUNT     ; 25088
    grad_b_hid:     resq HIDDEN_SIZE        ; 32
    grad_w_out:     resq W_OUTPUT_COUNT     ; 320
    grad_b_out:     resq OUTPUT_SIZE        ; 10

    ; --- Delta buffer for output layer ---
    delta_out:      resq OUTPUT_SIZE        ; 10

    ; --- Scratch variables ---
    cur_sample_idx: resq 1                  ; current sample index in sample_loop
    scale_factor:   resq 1                  ; saved for scale_buffer calls

    ; --- Training data (doubles) ---
    ; 60000 images * 784 pixels * 8 bytes = 376,320,000 bytes
    train_images:   resq 47040000           ; NUM_TRAIN * PIXELS_PER_IMAGE
    ; 60000 labels * 10 one-hot * 8 bytes = 4,800,000 bytes
    train_labels:   resq 600000             ; NUM_TRAIN * OUTPUT_SIZE
    ; 10000 images * 784 pixels * 8 bytes = 62,720,000 bytes
    test_images:    resq 7840000            ; NUM_TEST * PIXELS_PER_IMAGE
    ; 10000 labels * 10 one-hot * 8 bytes = 800,000 bytes
    test_labels:    resq 100000             ; NUM_TEST * OUTPUT_SIZE

    ; --- Statistics ---
    epoch_loss:     resq 1
    epoch_correct:  resq 1
    total_train_ns: resq 1

    ; --- Per-digit test stats ---
    digit_correct:  resq 10
    digit_total:    resq 10

    ; --- PRNG state ---
    lcg_state:      resq 1

    ; --- Shuffle index array ---
    shuffle_idx:    resd NUM_TRAIN          ; 60000 uint32 indices

; ============================================================
; Code
; ============================================================
section .text
global _start

; ------------------------------------------------------------
; init_rng: Seed PRNG from TSC. Leaf function.
; ------------------------------------------------------------
init_rng:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rel lcg_state], rax
    ret

; ------------------------------------------------------------
; next_random() -> xmm0: random double in [-0.5, 0.5)
; LCG with Knuth constants. Leaf function.
; ------------------------------------------------------------
next_random:
    mov     rax, [rel lcg_state]
    mov     rcx, 6364136223846793005
    imul    rax, rcx
    mov     rcx, 1442695040888963407
    add     rax, rcx
    mov     [rel lcg_state], rax

    shr     rax, 11
    cvtsi2sd xmm0, rax
    mov     rax, 1
    shl     rax, 53
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1             ; [0, 1)
    subsd   xmm0, [rel half_f]     ; [-0.5, 0.5)
    ret

; ------------------------------------------------------------
; next_random_uint(rdi: max_exclusive) -> rax: random in [0, max)
; Uses LCG, returns upper bits mod max. Leaf function.
; ------------------------------------------------------------
next_random_uint:
    push    rdi
    mov     rax, [rel lcg_state]
    mov     rcx, 6364136223846793005
    imul    rax, rcx
    mov     rcx, 1442695040888963407
    add     rax, rcx
    mov     [rel lcg_state], rax
    shr     rax, 33                 ; use upper 31 bits
    pop     rdi
    xor     edx, edx
    div     rdi                     ; rax = quotient, rdx = remainder
    mov     rax, rdx                ; result = remainder (in [0, max))
    ret

; ------------------------------------------------------------
; init_weights: Fill all weights/biases with Xavier random values.
; Hidden weights: [-0.0815, 0.0815)
; Output weights: [-0.378, 0.378)
; Biases: 0 (standard for Xavier)
; ------------------------------------------------------------
init_weights:
    push    rbp
    mov     rbp, rsp
    push    r12
    push    r13
    push    r14
    sub     rsp, 8              ; 4 pushes(32)+8=40. 8+40=48. 48%16==0.

    call    init_rng

    ; --- Hidden weights: W_HIDDEN_COUNT values scaled by xavier_hidden ---
    lea     r12, [rel w_hidden]
    mov     r13, W_HIDDEN_COUNT
.iw_wh:
    call    next_random             ; [-0.5, 0.5)
    addsd   xmm0, xmm0             ; multiply by 2 to get [-1, 1)
    movsd   xmm1, [rel xavier_hidden]
    mulsd   xmm0, xmm1             ; [-xavier, xavier)
    movsd   [r12], xmm0
    add     r12, 8
    dec     r13
    jnz     .iw_wh

    ; --- Hidden biases: zero ---
    lea     rdi, [rel b_hidden]
    mov     rsi, HIDDEN_SIZE
    call    zero_buffer

    ; --- Output weights: W_OUTPUT_COUNT values scaled by xavier_output ---
    lea     r12, [rel w_output]
    mov     r13, W_OUTPUT_COUNT
.iw_wo:
    call    next_random
    addsd   xmm0, xmm0             ; * 2 -> [-1, 1)
    movsd   xmm1, [rel xavier_output]
    mulsd   xmm0, xmm1             ; [-xavier, xavier)
    movsd   [r12], xmm0
    add     r12, 8
    dec     r13
    jnz     .iw_wo

    ; --- Output biases: zero ---
    lea     rdi, [rel b_output]
    mov     rsi, OUTPUT_SIZE
    call    zero_buffer

    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; ------------------------------------------------------------
; init_shuffle: Fill shuffle_idx with [0, 1, 2, ..., NUM_TRAIN-1]
; Leaf function.
; ------------------------------------------------------------
init_shuffle:
    lea     rdi, [rel shuffle_idx]
    xor     ecx, ecx
.is_loop:
    mov     [rdi + rcx*4], ecx
    inc     ecx
    cmp     ecx, NUM_TRAIN
    jl      .is_loop
    ret

; ------------------------------------------------------------
; shuffle_indices: Fisher-Yates shuffle on shuffle_idx array.
; Calls next_random_uint.
; ------------------------------------------------------------
shuffle_indices:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    ; 3 pushes (24). 8+24=32. 32%16==0.

    lea     r12, [rel shuffle_idx]
    mov     ebx, NUM_TRAIN - 1      ; i = N-1

.si_loop:
    cmp     ebx, 0
    jle     .si_done

    ; j = random in [0, i]
    lea     rdi, [rbx + 1]         ; max = i + 1
    call    next_random_uint        ; rax = j in [0, i]

    ; Swap shuffle_idx[i] and shuffle_idx[j]
    mov     ecx, [r12 + rbx*4]     ; tmp = arr[i]
    mov     edx, [r12 + rax*4]     ; arr[j]
    mov     [r12 + rbx*4], edx
    mov     [r12 + rax*4], ecx

    dec     ebx
    jmp     .si_loop

.si_done:
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ------------------------------------------------------------
; argmax(rdi: *doubles, rsi: count) -> rax: index of maximum
; Leaf function.
; ------------------------------------------------------------
argmax:
    xor     eax, eax            ; best_idx = 0
    movsd   xmm0, [rdi]        ; best_val = arr[0]
    mov     rcx, 1
.am_loop:
    cmp     rcx, rsi
    jge     .am_done
    movsd   xmm1, [rdi + rcx*8]
    ucomisd xmm1, xmm0
    jbe     .am_skip
    movsd   xmm0, xmm1
    mov     rax, rcx
.am_skip:
    inc     rcx
    jmp     .am_loop
.am_done:
    ret

; ------------------------------------------------------------
; _write_all(rdi: fd, rsi: *buf, rdx: count) -> rax: 0 ok, -1 err
; Loops sys_write until all bytes are written. Uses only syscalls.
; ------------------------------------------------------------
_write_all:
    push    rbx
    push    r12
    push    r13
    ; 3 pushes (24). 8+24=32. 32%16==0. No calls, only syscalls.

    mov     rbx, rdi            ; fd
    mov     r12, rsi            ; buf
    mov     r13, rdx            ; remaining

.wa_loop:
    test    r13, r13
    jz      .wa_done

    mov     eax, SYS_write
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    syscall

    test    rax, rax
    js      .wa_err

    add     r12, rax
    sub     r13, rax
    jmp     .wa_loop

.wa_done:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

.wa_err:
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; ------------------------------------------------------------
; _save_weights: Write network parameters to data/weights.bin
; Layout: w_hidden | b_hidden | w_output | b_output (raw doubles)
; Total: 203,600 bytes
; ------------------------------------------------------------
_save_weights:
    push    rbp
    mov     rbp, rsp
    push    rbx
    sub     rsp, 8              ; 2 pushes(16)+8=24. 8+24=32. 32%16==0.

    ; Print saving message
    lea     rdi, [rel msg_saving]
    mov     esi, msg_saving_len
    call    print_string

    ; sys_open(path, O_WRONLY|O_CREAT|O_TRUNC, 0644)
    mov     eax, SYS_open
    lea     rdi, [rel weights_path]
    mov     esi, 577            ; O_WRONLY(1) | O_CREAT(64) | O_TRUNC(512)
    mov     edx, 420            ; 0644 octal
    syscall
    test    rax, rax
    js      .sw_err
    mov     rbx, rax            ; fd

    ; Write w_hidden: 25088 doubles = 200704 bytes
    mov     rdi, rbx
    lea     rsi, [rel w_hidden]
    mov     edx, W_HIDDEN_COUNT * 8
    call    _write_all
    test    rax, rax
    js      .sw_close_err

    ; Write b_hidden: 32 doubles = 256 bytes
    mov     rdi, rbx
    lea     rsi, [rel b_hidden]
    mov     edx, HIDDEN_SIZE * 8
    call    _write_all
    test    rax, rax
    js      .sw_close_err

    ; Write w_output: 320 doubles = 2560 bytes
    mov     rdi, rbx
    lea     rsi, [rel w_output]
    mov     edx, W_OUTPUT_COUNT * 8
    call    _write_all
    test    rax, rax
    js      .sw_close_err

    ; Write b_output: 10 doubles = 80 bytes
    mov     rdi, rbx
    lea     rsi, [rel b_output]
    mov     edx, OUTPUT_SIZE * 8
    call    _write_all
    test    rax, rax
    js      .sw_close_err

    ; Close file
    mov     eax, SYS_close
    mov     rdi, rbx
    syscall

    ; Print done message
    lea     rdi, [rel msg_saved]
    mov     esi, msg_saved_len
    call    print_string

    add     rsp, 8
    pop     rbx
    pop     rbp
    ret

.sw_close_err:
    mov     eax, SYS_close
    mov     rdi, rbx
    syscall
.sw_err:
    add     rsp, 8
    pop     rbx
    pop     rbp
    ret

; ============================================================
; _start: Main entry point
; ============================================================
_start:
    ; RSP%16==0 at ELF entry

    ; --- Print title ---
    lea     rdi, [rel msg_title]
    mov     esi, msg_title_len
    call    print_string

    ; --- Load MNIST data ---
    lea     rdi, [rel train_images]
    call    load_train_images
    test    rax, rax
    js      .load_error

    lea     rdi, [rel train_labels]
    call    load_train_labels
    test    rax, rax
    js      .load_error

    lea     rdi, [rel test_images]
    call    load_test_images
    test    rax, rax
    js      .load_error

    lea     rdi, [rel test_labels]
    call    load_test_labels
    test    rax, rax
    js      .load_error

    ; --- Initialize network ---
    lea     rdi, [rel msg_train]
    mov     esi, msg_train_len
    call    print_string

    call    init_weights
    call    init_shuffle

    ; --- Start training timer ---
    call    timer_start

    ; --- Epoch loop ---
    xor     r12d, r12d              ; r12 = epoch counter

.epoch_loop:
    cmp     r12, MAX_EPOCHS
    jge     .training_done

    ; Zero epoch stats
    xorpd   xmm0, xmm0
    movsd   [rel epoch_loss], xmm0
    mov     qword [rel epoch_correct], 0

    ; Shuffle training indices
    call    shuffle_indices

    ; --- Batch loop ---
    xor     r13d, r13d              ; r13 = batch start index

.batch_loop:
    cmp     r13, NUM_TRAIN
    jge     .batch_done

    ; Zero gradient accumulators
    lea     rdi, [rel grad_w_hid]
    mov     rsi, W_HIDDEN_COUNT
    call    zero_buffer

    lea     rdi, [rel grad_b_hid]
    mov     rsi, HIDDEN_SIZE
    call    zero_buffer

    lea     rdi, [rel grad_w_out]
    mov     rsi, W_OUTPUT_COUNT
    call    zero_buffer

    lea     rdi, [rel grad_b_out]
    mov     rsi, OUTPUT_SIZE
    call    zero_buffer

    ; --- Sample loop within batch ---
    xor     r15d, r15d              ; r15 = sample offset within batch

.sample_loop:
    ; Check batch boundary
    mov     rax, r13
    add     rax, r15
    cmp     rax, NUM_TRAIN
    jge     .sample_done
    cmp     r15, BATCH_SIZE
    jge     .sample_done

    ; Get shuffled sample index -> save to BSS (no push, keeps stack aligned)
    lea     rcx, [rel shuffle_idx]
    mov     rax, r13
    add     rax, r15
    mov     eax, [rcx + rax*4]     ; eax = shuffled sample index
    mov     [rel cur_sample_idx], rax

    ; Compute image pointer: train_images + sample_idx * 784 * 8
    imul    rbx, rax, PIXELS_PER_IMAGE * 8
    lea     r14, [rel train_images]
    add     r14, rbx                ; r14 = image pointer (callee-saved)

    ; --- Forward pass: hidden layer ---
    mov     rdi, r14
    lea     rsi, [rel w_hidden]
    lea     rdx, [rel b_hidden]
    lea     rcx, [rel hidden_out]
    mov     r8, INPUT_SIZE
    mov     r9, HIDDEN_SIZE
    call    forward_sigmoid

    ; --- Forward pass: output layer (linear, pre-softmax) ---
    lea     rdi, [rel hidden_out]
    lea     rsi, [rel w_output]
    lea     rdx, [rel b_output]
    lea     rcx, [rel raw_output]
    mov     r8, HIDDEN_SIZE
    mov     r9, OUTPUT_SIZE
    call    forward_linear

    ; --- Softmax ---
    lea     rdi, [rel raw_output]
    lea     rsi, [rel softmax_out]
    mov     edx, OUTPUT_SIZE
    call    softmax

    ; --- Compute cross-entropy loss: -ln(softmax_out[true_class]) ---
    ; Get true class from label byte via argmax on one-hot
    mov     rax, [rel cur_sample_idx]
    imul    rax, OUTPUT_SIZE * 8
    lea     rdi, [rel train_labels]
    add     rdi, rax
    mov     rsi, OUTPUT_SIZE
    call    argmax                  ; rax = true class index
    mov     rbx, rax                ; rbx = true class (callee-saved)

    ; loss_sample = -ln(softmax_out[true_class])
    lea     rcx, [rel softmax_out]
    movsd   xmm0, [rcx + rbx*8]

    ; Clamp to avoid ln(0): min 1e-15
    mov     rax, 0x3CD203AF9EE75616
    movq    xmm6, rax
    maxsd   xmm0, xmm6

    call    ln_approx
    mulsd   xmm0, [rel neg_one_f]
    addsd   xmm0, [rel epoch_loss]
    movsd   [rel epoch_loss], xmm0

    ; --- Check if prediction is correct ---
    lea     rdi, [rel softmax_out]
    mov     rsi, OUTPUT_SIZE
    call    argmax                  ; rax = predicted class

    cmp     rax, rbx                ; predicted == true_class?
    jne     .not_correct
    inc     qword [rel epoch_correct]
.not_correct:

    ; --- Compute output deltas: delta_out[i] = softmax_out[i] - target[i] ---
    mov     rax, [rel cur_sample_idx]
    imul    rax, OUTPUT_SIZE * 8
    lea     rcx, [rel train_labels]
    add     rcx, rax                ; rcx = label one-hot ptr

    xor     edx, edx
.delta_loop:
    cmp     edx, OUTPUT_SIZE
    jge     .delta_done
    lea     rdi, [rel softmax_out]
    movsd   xmm0, [rdi + rdx*8]
    subsd   xmm0, [rcx + rdx*8]
    lea     rdi, [rel delta_out]
    movsd   [rdi + rdx*8], xmm0
    inc     edx
    jmp     .delta_loop
.delta_done:

    ; --- Backward pass: output layer ---
    ; backward_output_softmax needs stack arg [rbp+16] = output_size
    ; Since _start has no frame, we use RSP-relative addressing.
    ; Push 1 arg: must push padding too to stay 16-byte aligned.
    lea     rdi, [rel softmax_out]
    mov     rax, [rel cur_sample_idx]
    imul    rax, OUTPUT_SIZE * 8
    lea     rsi, [rel train_labels]
    add     rsi, rax
    lea     rdx, [rel hidden_out]
    lea     rcx, [rel grad_w_out]
    lea     r8, [rel grad_b_out]
    mov     r9, HIDDEN_SIZE
    sub     rsp, 16                 ; 8 arg + 8 padding for alignment
    mov     qword [rsp], OUTPUT_SIZE
    call    backward_output_softmax
    add     rsp, 16

    ; --- Backward pass: hidden layer ---
    ; 3 stack args + 8 padding = 32 bytes (maintains 16-byte alignment)
    lea     rdi, [rel hidden_out]
    mov     rsi, r14                ; input (image pointer)
    lea     rdx, [rel delta_out]
    lea     rcx, [rel w_output]
    lea     r8, [rel grad_w_hid]
    lea     r9, [rel grad_b_hid]
    sub     rsp, 32                 ; 3 args * 8 + 8 padding
    mov     qword [rsp], INPUT_SIZE
    mov     qword [rsp+8], HIDDEN_SIZE
    mov     qword [rsp+16], OUTPUT_SIZE
    call    backward_hidden_sigmoid
    add     rsp, 32

    inc     r15
    jmp     .sample_loop

.sample_done:
    ; --- Scale gradients by 1/batch_size ---
    mov     rax, r15                ; actual samples in this batch
    test    rax, rax
    jz      .next_batch

    ; inv_actual_batch = 1.0 / actual_batch_size
    cvtsi2sd xmm1, rax
    movsd   xmm0, [rel one_f]
    divsd   xmm0, xmm1
    movsd   [rel scale_factor], xmm0  ; save to BSS (xmm regs are caller-saved)

    ; Scale all gradient buffers
    lea     rdi, [rel grad_w_hid]
    mov     rsi, W_HIDDEN_COUNT
    movsd   xmm0, [rel scale_factor]
    call    scale_buffer

    lea     rdi, [rel grad_b_hid]
    mov     rsi, HIDDEN_SIZE
    movsd   xmm0, [rel scale_factor]
    call    scale_buffer

    lea     rdi, [rel grad_w_out]
    mov     rsi, W_OUTPUT_COUNT
    movsd   xmm0, [rel scale_factor]
    call    scale_buffer

    lea     rdi, [rel grad_b_out]
    mov     rsi, OUTPUT_SIZE
    movsd   xmm0, [rel scale_factor]
    call    scale_buffer

    ; --- Update weights ---
    lea     rdi, [rel w_hidden]
    lea     rsi, [rel grad_w_hid]
    mov     edx, W_HIDDEN_COUNT
    movsd   xmm0, [rel learning_rate]
    call    update_weights

    lea     rdi, [rel b_hidden]
    lea     rsi, [rel grad_b_hid]
    mov     edx, HIDDEN_SIZE
    movsd   xmm0, [rel learning_rate]
    call    update_weights

    lea     rdi, [rel w_output]
    lea     rsi, [rel grad_w_out]
    mov     edx, W_OUTPUT_COUNT
    movsd   xmm0, [rel learning_rate]
    call    update_weights

    lea     rdi, [rel b_output]
    lea     rsi, [rel grad_b_out]
    mov     edx, OUTPUT_SIZE
    movsd   xmm0, [rel learning_rate]
    call    update_weights

.next_batch:
    add     r13, BATCH_SIZE
    jmp     .batch_loop

.batch_done:
    ; --- Print epoch stats ---
    ; "Epoch N/30 | Loss: X.XXXX | Accuracy: XX.XX%"
    lea     rdi, [rel msg_epoch]
    mov     esi, msg_epoch_len
    call    print_string

    ; Epoch number (1-indexed)
    mov     rdi, r12
    inc     rdi
    call    print_uint64

    lea     rdi, [rel msg_slash]
    mov     esi, msg_slash_len
    call    print_string

    mov     rdi, MAX_EPOCHS
    call    print_uint64

    lea     rdi, [rel msg_loss]
    mov     esi, msg_loss_len
    call    print_string

    ; Average loss
    movsd   xmm0, [rel epoch_loss]
    mov     rax, NUM_TRAIN
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1
    call    print_double

    lea     rdi, [rel msg_acc]
    mov     esi, msg_acc_len
    call    print_string

    ; Accuracy as percentage
    mov     rax, [rel epoch_correct]
    cvtsi2sd xmm0, rax
    mov     rax, NUM_TRAIN
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1             ; fraction correct
    call    print_percent

    call    print_newline

    inc     r12
    jmp     .epoch_loop

.training_done:
    ; Stop training timer
    call    timer_stop
    call    timer_get_elapsed_ns
    mov     [rel total_train_ns], rax

    ; Save trained weights to disk for inference server
    call    _save_weights

    ; ============================================================
    ; Test evaluation
    ; ============================================================
    lea     rdi, [rel msg_results]
    mov     esi, msg_results_len
    call    print_string

    ; Zero per-digit stats
    lea     rdi, [rel digit_correct]
    mov     rsi, 10
    call    zero_buffer
    lea     rdi, [rel digit_total]
    mov     rsi, 10
    call    zero_buffer

    xor     r13d, r13d              ; r13 = test sample index
    xor     r15d, r15d              ; r15 = total correct

.test_loop:
    cmp     r13, NUM_TEST
    jge     .test_done

    ; Image pointer
    mov     rax, r13
    imul    rax, PIXELS_PER_IMAGE * 8
    lea     r14, [rel test_images]
    add     r14, rax

    ; Forward pass
    mov     rdi, r14
    lea     rsi, [rel w_hidden]
    lea     rdx, [rel b_hidden]
    lea     rcx, [rel hidden_out]
    mov     r8, INPUT_SIZE
    mov     r9, HIDDEN_SIZE
    call    forward_sigmoid

    lea     rdi, [rel hidden_out]
    lea     rsi, [rel w_output]
    lea     rdx, [rel b_output]
    lea     rcx, [rel raw_output]
    mov     r8, HIDDEN_SIZE
    mov     r9, OUTPUT_SIZE
    call    forward_linear

    lea     rdi, [rel raw_output]
    lea     rsi, [rel softmax_out]
    mov     edx, OUTPUT_SIZE
    call    softmax

    ; Predicted class
    lea     rdi, [rel softmax_out]
    mov     rsi, OUTPUT_SIZE
    call    argmax
    mov     rbx, rax                ; rbx = predicted

    ; True class
    mov     rax, r13
    imul    rax, OUTPUT_SIZE * 8
    lea     rdi, [rel test_labels]
    add     rdi, rax
    mov     rsi, OUTPUT_SIZE
    call    argmax                  ; rax = true class

    ; Track per-digit total
    lea     rcx, [rel digit_total]
    inc     qword [rcx + rax*8]

    ; Check correct
    cmp     rbx, rax
    jne     .test_not_correct
    inc     r15
    lea     rcx, [rel digit_correct]
    inc     qword [rcx + rax*8]
.test_not_correct:

    inc     r13
    jmp     .test_loop

.test_done:
    ; Print overall accuracy
    lea     rdi, [rel msg_overall]
    mov     esi, msg_overall_len
    call    print_string

    ; Accuracy percentage
    cvtsi2sd xmm0, r15
    mov     rax, NUM_TEST
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1
    call    print_percent

    ; Print " (correct/total)"
    lea     rdi, [rel msg_lparen]
    mov     esi, msg_lparen_len
    call    print_string

    mov     rdi, r15
    call    print_uint64

    lea     rdi, [rel msg_of]
    mov     esi, msg_of_len
    call    print_string

    mov     rdi, NUM_TEST
    call    print_uint64

    lea     rdi, [rel msg_rparen]
    mov     esi, msg_rparen_len
    call    print_string

    call    print_newline

    ; Print per-digit accuracy
    lea     rdi, [rel msg_perdigit]
    mov     esi, msg_perdigit_len
    call    print_string

    xor     r13d, r13d              ; digit counter
.digit_loop:
    cmp     r13, 10
    jge     .digit_done

    lea     rdi, [rel msg_space2]
    mov     esi, msg_space2_len
    call    print_string

    mov     rdi, r13
    call    print_uint64

    lea     rdi, [rel msg_colon]
    mov     esi, msg_colon_len
    call    print_string

    ; Per-digit accuracy
    lea     rcx, [rel digit_correct]
    mov     rax, [rcx + r13*8]
    cvtsi2sd xmm0, rax
    lea     rcx, [rel digit_total]
    mov     rax, [rcx + r13*8]
    cvtsi2sd xmm1, rax

    ; Avoid division by zero
    xorpd   xmm2, xmm2
    ucomisd xmm1, xmm2
    je      .digit_skip_pct
    divsd   xmm0, xmm1
    call    print_percent
    jmp     .digit_next

.digit_skip_pct:
    ; Print "N/A" if no samples for this digit
    mov     rdi, 0
    call    print_uint64

.digit_next:
    call    print_newline

    inc     r13
    jmp     .digit_loop

.digit_done:
    ; Print timing
    mov     rdi, [rel total_train_ns]
    mov     rsi, MAX_EPOCHS
    call    timer_print_elapsed

    jmp     .exit

.load_error:
    lea     rdi, [rel msg_err_load]
    mov     esi, msg_err_load_len
    call    print_string

.exit:
    mov     eax, SYS_exit
    xor     edi, edi
    syscall

section .note.GNU-stack noalloc noexec nowrite progbits
