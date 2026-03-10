; SPDX-License-Identifier: Apache-2.0
; Copyright (c) 2026-present Steven Baumann
; https://github.com/SBNovaScript/nasm-learn-complex
;

; include/constants.inc
; Shared constants for NASM Learn Complex (MNIST)

%ifndef CONSTANTS_INC
%define CONSTANTS_INC

; --- Syscall numbers ---
%define SYS_read            0
%define SYS_write           1
%define SYS_open            2
%define SYS_close           3
%define SYS_exit            60
%define SYS_clock_gettime   228

%define STDOUT              1
%define CLOCK_MONOTONIC     1
%define O_RDONLY            0

; --- Network dimensions ---
%define INPUT_SIZE          784
%define HIDDEN_SIZE         32
%define OUTPUT_SIZE         10

; --- Derived sizes (weight counts) ---
%define W_HIDDEN_COUNT      25088   ; INPUT_SIZE * HIDDEN_SIZE
%define W_OUTPUT_COUNT      320     ; HIDDEN_SIZE * OUTPUT_SIZE

; --- Training parameters ---
%define MAX_EPOCHS          30
%define BATCH_SIZE          32
%define NUM_TRAIN           60000
%define NUM_TEST            10000
%define PIXELS_PER_IMAGE    784

; --- MNIST file constants ---
%define IMG_HEADER_SIZE     16
%define LBL_HEADER_SIZE     8
%define IMG_MAGIC           0x00000803
%define LBL_MAGIC           0x00000801

%endif
