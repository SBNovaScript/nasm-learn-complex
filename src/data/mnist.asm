; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026-present Steven Baumann
; https://github.com/SBNovaScript/nasm-learn-complex
;

; src/data/mnist.asm
; MNIST IDX file parser with normalization
;
; Reads MNIST binary files, normalizes pixels to doubles [0,1],
; one-hot encodes labels to 10-element double vectors.
;
; Uses sys_open/sys_read/sys_close for file I/O.

bits 64
default rel

%include "constants.inc"

extern print_string
extern print_newline

section .rodata
    align 8
    inv_255:        dq 0.003921568627450980  ; 1.0 / 255.0
    one_f:          dq 1.0

    msg_loading:    db "Loading "
    msg_loading_len equ $ - msg_loading
    msg_dots:       db "..."
    msg_dots_len    equ $ - msg_dots
    msg_done:       db " done.", 10
    msg_done_len    equ $ - msg_done
    msg_err_open:   db "Error: could not open file", 10
    msg_err_open_len equ $ - msg_err_open
    msg_err_read:   db "Error: could not read file", 10
    msg_err_read_len equ $ - msg_err_read
    msg_err_magic:  db "Error: bad magic number", 10
    msg_err_magic_len equ $ - msg_err_magic

section .bss
    ; Raw byte buffers for file reading
    raw_train_img:  resb 47040016   ; 16 header + 60000*784
    raw_train_lbl:  resb 60008      ; 8 header + 60000
    raw_test_img:   resb 7840016    ; 16 header + 10000*784
    raw_test_lbl:   resb 10008      ; 8 header + 10000

section .data
    train_img_path: db "data/train-images-idx3-ubyte", 0
    train_lbl_path: db "data/train-labels-idx1-ubyte", 0
    test_img_path:  db "data/t10k-images-idx3-ubyte", 0
    test_lbl_path:  db "data/t10k-labels-idx1-ubyte", 0

section .text
global load_train_images
global load_train_labels
global load_test_images
global load_test_labels
global get_raw_train_labels

; ============================================================
; _read_file(rdi: *path, rsi: *buffer, rdx: max_bytes) -> rax: bytes_read
; Opens file, reads in a loop, closes. Returns bytes read or -1 on error.
; ============================================================
_read_file:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8              ; 6 pushes(48)+8=56. 8+56=64. 64%16==0.

    mov     r14, rdi            ; path (null-terminated)
    mov     r12, rsi            ; buffer
    mov     r13, rdx            ; max bytes
    xor     r15d, r15d          ; total bytes read

    ; Print "Loading <path>..."
    lea     rdi, [rel msg_loading]
    mov     esi, msg_loading_len
    call    print_string

    ; Measure path length for printing
    mov     rdi, r14
    xor     ecx, ecx
.rf_pathlen:
    cmp     byte [r14 + rcx], 0
    je      .rf_pathlen_done
    inc     ecx
    jmp     .rf_pathlen
.rf_pathlen_done:
    mov     rdi, r14
    mov     esi, ecx
    call    print_string

    lea     rdi, [rel msg_dots]
    mov     esi, msg_dots_len
    call    print_string

    ; sys_open(path, O_RDONLY, 0)
    mov     eax, SYS_open
    mov     rdi, r14
    xor     esi, esi            ; O_RDONLY
    xor     edx, edx
    syscall
    test    rax, rax
    js      .rf_err_open
    mov     rbx, rax            ; fd

    ; Read loop
.rf_read_loop:
    mov     rax, r13
    sub     rax, r15
    test    rax, rax
    jz      .rf_read_done

    ; Cap read size
    mov     rdx, r13
    sub     rdx, r15
    mov     rcx, 0x7FFFF000
    cmp     rdx, rcx
    cmova   rdx, rcx

    mov     eax, SYS_read
    mov     rdi, rbx
    lea     rsi, [r12 + r15]
    syscall

    test    rax, rax
    js      .rf_err_read
    jz      .rf_read_done       ; EOF

    add     r15, rax
    jmp     .rf_read_loop

.rf_read_done:
    mov     eax, SYS_close
    mov     rdi, rbx
    syscall

    lea     rdi, [rel msg_done]
    mov     esi, msg_done_len
    call    print_string

    mov     rax, r15
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

.rf_err_open:
    lea     rdi, [rel msg_err_open]
    mov     esi, msg_err_open_len
    call    print_string
    mov     rax, -1
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

.rf_err_read:
    push    rax
    mov     eax, SYS_close
    mov     rdi, rbx
    syscall
    pop     rax
    lea     rdi, [rel msg_err_read]
    mov     esi, msg_err_read_len
    call    print_string
    mov     rax, -1
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ============================================================
; _normalize_pixels(rdi: *double_out, rsi: *byte_in, ecx: pixel_count)
; Converts each byte [0,255] to double [0.0, 1.0]. Leaf function.
; ============================================================
_normalize_pixels:
    xor     edx, edx
    test    ecx, ecx
    jz      .np_done
.np_loop:
    movzx   eax, byte [rsi + rdx]
    cvtsi2sd xmm0, eax
    mulsd   xmm0, [rel inv_255]
    movsd   [rdi + rdx*8], xmm0
    inc     rdx
    cmp     edx, ecx
    jl      .np_loop
.np_done:
    ret

; ============================================================
; _onehot_encode(rdi: *double_out, rsi: *byte_labels, ecx: count)
; For each label byte (0-9), writes a 10-element one-hot double vector.
; ============================================================
_onehot_encode:
    push    rbx
    push    r12
    push    r13

    mov     r12, rdi            ; output base
    mov     r13, rsi            ; label bytes
    mov     edx, ecx            ; count
    xor     ebx, ebx            ; sample index

    test    edx, edx
    jz      .oh_done

.oh_loop:
    ; Output offset = sample * 80 (10 doubles * 8 bytes)
    mov     rax, rbx
    imul    rax, 80
    lea     rdi, [r12 + rax]

    ; Zero 10 doubles
    xorpd   xmm0, xmm0
    movsd   [rdi],      xmm0
    movsd   [rdi + 8],  xmm0
    movsd   [rdi + 16], xmm0
    movsd   [rdi + 24], xmm0
    movsd   [rdi + 32], xmm0
    movsd   [rdi + 40], xmm0
    movsd   [rdi + 48], xmm0
    movsd   [rdi + 56], xmm0
    movsd   [rdi + 64], xmm0
    movsd   [rdi + 72], xmm0

    ; Set the correct class to 1.0
    movzx   ecx, byte [r13 + rbx]
    movsd   xmm1, [rel one_f]
    movsd   [rdi + rcx*8], xmm1

    inc     rbx
    cmp     ebx, edx
    jl      .oh_loop

.oh_done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================
; load_train_images(rdi: *double_buf) -> rax: 0 success, -1 error
; ============================================================
load_train_images:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    sub     rsp, 16             ; 3 pushes(24)+16=40. 8+40=48. 48%16==0.

    mov     r12, rdi

    lea     rdi, [rel train_img_path]
    lea     rsi, [rel raw_train_img]
    mov     edx, 47040016
    call    _read_file
    test    rax, rax
    js      .lti_err

    ; Validate magic
    lea     rbx, [rel raw_train_img]
    mov     eax, [rbx]
    bswap   eax
    cmp     eax, IMG_MAGIC
    jne     .lti_bad_magic

    ; Normalize pixels
    mov     rdi, r12
    lea     rsi, [rbx + IMG_HEADER_SIZE]
    mov     ecx, NUM_TRAIN * PIXELS_PER_IMAGE
    call    _normalize_pixels

    xor     eax, eax
    add     rsp, 16
    pop     r12
    pop     rbx
    pop     rbp
    ret

.lti_bad_magic:
    lea     rdi, [rel msg_err_magic]
    mov     esi, msg_err_magic_len
    call    print_string
.lti_err:
    mov     rax, -1
    add     rsp, 16
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ============================================================
; load_train_labels(rdi: *onehot_buf) -> rax: 0 success, -1 error
; ============================================================
load_train_labels:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    sub     rsp, 16

    mov     r12, rdi

    lea     rdi, [rel train_lbl_path]
    lea     rsi, [rel raw_train_lbl]
    mov     edx, 60008
    call    _read_file
    test    rax, rax
    js      .ltl_err

    lea     rbx, [rel raw_train_lbl]
    mov     eax, [rbx]
    bswap   eax
    cmp     eax, LBL_MAGIC
    jne     .ltl_bad_magic

    mov     rdi, r12
    lea     rsi, [rbx + LBL_HEADER_SIZE]
    mov     ecx, NUM_TRAIN
    call    _onehot_encode

    xor     eax, eax
    add     rsp, 16
    pop     r12
    pop     rbx
    pop     rbp
    ret

.ltl_bad_magic:
    lea     rdi, [rel msg_err_magic]
    mov     esi, msg_err_magic_len
    call    print_string
.ltl_err:
    mov     rax, -1
    add     rsp, 16
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ============================================================
; load_test_images(rdi: *double_buf) -> rax: 0 success, -1 error
; ============================================================
load_test_images:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    sub     rsp, 16

    mov     r12, rdi

    lea     rdi, [rel test_img_path]
    lea     rsi, [rel raw_test_img]
    mov     edx, 7840016
    call    _read_file
    test    rax, rax
    js      .ltei_err

    lea     rbx, [rel raw_test_img]
    mov     eax, [rbx]
    bswap   eax
    cmp     eax, IMG_MAGIC
    jne     .ltei_bad_magic

    mov     rdi, r12
    lea     rsi, [rbx + IMG_HEADER_SIZE]
    mov     ecx, NUM_TEST * PIXELS_PER_IMAGE
    call    _normalize_pixels

    xor     eax, eax
    add     rsp, 16
    pop     r12
    pop     rbx
    pop     rbp
    ret

.ltei_bad_magic:
    lea     rdi, [rel msg_err_magic]
    mov     esi, msg_err_magic_len
    call    print_string
.ltei_err:
    mov     rax, -1
    add     rsp, 16
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ============================================================
; load_test_labels(rdi: *onehot_buf) -> rax: 0 success, -1 error
; ============================================================
load_test_labels:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    sub     rsp, 16

    mov     r12, rdi

    lea     rdi, [rel test_lbl_path]
    lea     rsi, [rel raw_test_lbl]
    mov     edx, 10008
    call    _read_file
    test    rax, rax
    js      .ltel_err

    lea     rbx, [rel raw_test_lbl]
    mov     eax, [rbx]
    bswap   eax
    cmp     eax, LBL_MAGIC
    jne     .ltel_bad_magic

    mov     rdi, r12
    lea     rsi, [rbx + LBL_HEADER_SIZE]
    mov     ecx, NUM_TEST
    call    _onehot_encode

    xor     eax, eax
    add     rsp, 16
    pop     r12
    pop     rbx
    pop     rbp
    ret

.ltel_bad_magic:
    lea     rdi, [rel msg_err_magic]
    mov     esi, msg_err_magic_len
    call    print_string
.ltel_err:
    mov     rax, -1
    add     rsp, 16
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ============================================================
; get_raw_train_labels() -> rax: pointer to raw label bytes (after header)
; Used by main to find argmax of true label for accuracy counting.
; ============================================================
get_raw_train_labels:
    lea     rax, [rel raw_train_lbl + LBL_HEADER_SIZE]
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
