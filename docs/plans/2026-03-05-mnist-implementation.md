# MNIST Neural Network Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a pure NASM x86-64 neural network (784-32-10) that trains on MNIST and classifies handwritten digits with ~96% accuracy.

**Architecture:** Three-layer feedforward network with sigmoid hidden activation, softmax output, cross-entropy loss, and mini-batch SGD. Data loaded at runtime from MNIST IDX binary files via raw Linux syscalls. No libc.

**Tech Stack:** NASM assembler, GNU ld linker, Linux x86-64 syscalls, SSE2+SSE4.1

---

### Task 1: Project Scaffolding — Makefile, constants.inc, .gitignore

**Files:**
- Create: `Makefile`
- Create: `include/constants.inc`
- Create: `.gitignore`
- Create: `scripts/download_mnist.sh`

**Step 1: Create .gitignore**

```
build/
data/*.ubyte
data/*.gz
*.o
```

**Step 2: Create Makefile**

```makefile
NASM      = nasm
NFLAGS    = -f elf64 -g -F dwarf -I include/
LD        = ld
LDFLAGS   =

SRCDIR    = src
INCDIR    = include
BUILDDIR  = build

SRCS      = $(shell find $(SRCDIR) -name '*.asm')
OBJS      = $(patsubst $(SRCDIR)/%.asm,$(BUILDDIR)/%.o,$(SRCS))

TARGET    = $(BUILDDIR)/mnistlearn

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(LD) $(LDFLAGS) -o $@ $^

$(BUILDDIR)/%.o: $(SRCDIR)/%.asm $(wildcard $(INCDIR)/*.inc)
	@mkdir -p $(dir $@)
	$(NASM) $(NFLAGS) -o $@ $<

clean:
	rm -rf $(BUILDDIR)
```

**Step 3: Create include/constants.inc**

```nasm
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

; --- Derived sizes (weights) ---
%define W_HIDDEN_COUNT      25088   ; 784 * 32
%define W_OUTPUT_COUNT      320     ; 32 * 10
%define TOTAL_PARAMS        25492   ; 25088 + 32 + 320 + 10 + 32 + 10

; --- Training parameters ---
%define MAX_EPOCHS          30
%define BATCH_SIZE          32
%define NUM_TRAIN           60000
%define NUM_TEST            10000
%define PIXELS_PER_IMAGE    784

; --- MNIST file constants ---
%define IMG_HEADER_SIZE     16
%define LBL_HEADER_SIZE     8

%endif
```

**Step 4: Create scripts/download_mnist.sh**

```bash
#!/bin/bash
# Downloads MNIST dataset files
set -e
mkdir -p data
cd data
BASE="https://storage.googleapis.com/cvdf-datasets/mnist"
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
         t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
    if [ ! -f "${f%.gz}" ]; then
        echo "Downloading $f..."
        curl -O "$BASE/$f"
        gunzip "$f"
    fi
done
echo "MNIST data ready in data/"
```

**Step 5: Commit**

```bash
git add .gitignore Makefile include/constants.inc scripts/download_mnist.sh docs/
git commit -m "feat: project scaffolding with Makefile, constants, MNIST download"
```

---

### Task 2: Math Module — exp.asm, sigmoid.asm, ln.asm

Port exp and sigmoid from nasmlearnsimple. Add natural log for cross-entropy.

**Files:**
- Create: `src/math/exp.asm` (port from simple)
- Create: `src/math/sigmoid.asm` (port from simple)
- Create: `src/math/ln.asm` (NEW — natural logarithm)
- Create: `src/math/dot.asm` (port from simple)

**Step 1: Port exp.asm** — Copy from nasmlearnsimple, identical.

**Step 2: Port sigmoid.asm** — Copy from nasmlearnsimple, identical.

**Step 3: Port dot.asm** — Copy from nasmlearnsimple, identical.

**Step 4: Create src/math/ln.asm**

Natural log via the identity: ln(x) = (exponent + ln_mantissa) * ln(2)
Uses the decomposition x = 2^e * m where 1 <= m < 2, then approximates ln(m)
with a minimax polynomial.

```nasm
; ln_approx(xmm0: x) -> xmm0: ln(x)
; For x <= 0, returns -infinity (0xFFF0000000000000)
; Uses: extract exponent via bit manipulation, polynomial for ln(mantissa)
;
; Algorithm:
;   1. Extract e and m from IEEE 754: x = 2^e * m, 1 <= m < 2
;   2. Compute t = (m - 1) / (m + 1)  (maps [1,2) to [0, 1/3))
;   3. ln(m) = 2*t + 2*t^3/3 + 2*t^5/5 + 2*t^7/7 + ... (Padé-like series)
;   4. ln(x) = e * ln(2) + ln(m)
```

**Step 5: Commit**

```bash
git add src/math/
git commit -m "feat: add math modules (exp, sigmoid, dot, ln)"
```

---

### Task 3: Softmax Module

**Files:**
- Create: `src/math/softmax.asm`

**Step 1: Implement softmax**

```nasm
; softmax(rdi: *input, rsi: *output, rdx: count)
;
; Algorithm (numerically stable):
;   1. Find max of input[0..count-1]
;   2. For each i: output[i] = exp(input[i] - max)
;   3. Compute sum of output[0..count-1]
;   4. For each i: output[i] /= sum
;
; Non-leaf: calls exp_approx
```

**Step 2: Commit**

```bash
git add src/math/softmax.asm
git commit -m "feat: add numerically stable softmax"
```

---

### Task 4: I/O Module — print.asm, string.asm

**Files:**
- Create: `src/io/print.asm` (port + extend)
- Create: `src/io/string.asm` (port from simple)

Port print.asm and string.asm from nasmlearnsimple. Add print_percent for accuracy display.

**Step 1: Port string.asm** — identical to nasmlearnsimple

**Step 2: Port and extend print.asm** — Add print_percent(xmm0: value) that prints "XX.XX%"

**Step 3: Commit**

```bash
git add src/io/
git commit -m "feat: add I/O modules with percent printing"
```

---

### Task 5: MNIST Data Loader

**Files:**
- Create: `src/data/mnist.asm`

This is the most novel module. Must:
1. Open IDX files via sys_open
2. Read into raw byte buffers (in .bss)
3. Parse big-endian headers via bswap
4. Normalize pixel bytes to doubles (byte / 255.0)
5. One-hot encode labels to 10-element double arrays

**Step 1: Implement file reading helpers**

```nasm
; read_file(rdi: *path, rsi: *buffer, rdx: max_bytes) -> rax: bytes_read
;   Opens file, reads up to max_bytes into buffer, closes file.
;   Returns bytes read or negative on error.
;   Uses sys_open, sys_read (in loop for large files), sys_close.
```

Note: sys_read may return fewer bytes than requested for large reads.
Must loop until all bytes are read or EOF.

**Step 2: Implement MNIST parsers**

```nasm
; load_mnist_images(rdi: *path, rsi: *raw_buf, rdx: *double_buf, rcx: expected_count)
;   -> rax: 0 on success, negative on error
;   Reads IDX3 file, validates header, normalizes pixels to doubles.

; load_mnist_labels(rdi: *path, rsi: *raw_buf, rdx: *onehot_buf, rcx: expected_count)
;   -> rax: 0 on success, negative on error
;   Reads IDX1 file, validates header, one-hot encodes labels.
```

**Step 3: Commit**

```bash
git add src/data/mnist.asm
git commit -m "feat: add MNIST IDX file parser with normalization"
```

---

### Task 6: Forward Pass (generalized for large layers)

**Files:**
- Create: `src/nn/forward.asm`

The nasmlearnsimple forward.asm already handles arbitrary layer sizes via
in_count/out_count parameters. We need two variants:

1. `forward_sigmoid` — for hidden layer (same as nasmlearnsimple's forward_layer)
2. `forward_linear` — for output layer pre-softmax (dot + bias, NO activation)

Softmax is applied separately after computing all 10 raw outputs.

**Step 1: Implement forward_sigmoid**

```nasm
; forward_sigmoid(rdi: *input, rsi: *weights, rdx: *biases,
;                 rcx: *output, r8: in_count, r9: out_count)
; Same as nasmlearnsimple forward_layer.
```

**Step 2: Implement forward_linear**

```nasm
; forward_linear(rdi: *input, rsi: *weights, rdx: *biases,
;                rcx: *output, r8: in_count, r9: out_count)
; Same but WITHOUT sigmoid — just dot + bias, store raw value.
```

**Step 3: Commit**

```bash
git add src/nn/forward.asm
git commit -m "feat: add forward pass (sigmoid and linear variants)"
```

---

### Task 7: Backward Pass (generalized for MNIST)

**Files:**
- Create: `src/nn/backward.asm`

Completely new compared to nasmlearnsimple. Must handle arbitrary sizes.

**Step 1: Implement backward_output_softmax**

```nasm
; backward_output_softmax(rdi: *softmax_out, rsi: *target_onehot,
;                          rdx: *hidden_out, rcx: *grad_w, r8: *grad_b,
;                          r9: hidden_size)
;   stack arg [rbp+16]: output_size
;
; For softmax+cross-entropy, delta[i] = softmax_out[i] - target[i]
; Then: grad_b[i] = delta[i]
;       grad_w[j*output_size + i] = hidden_out[j] * delta[i]
;
; Accumulates into grad buffers (caller must zero them per batch).
```

**Step 2: Implement backward_hidden_sigmoid**

```nasm
; backward_hidden_sigmoid(rdi: *hidden_out, rsi: *input, rdx: *delta_out,
;                          rcx: *w_output, r8: *grad_w, r9: *grad_b)
;   stack args [rbp+16]: input_size, [rbp+24]: hidden_size, [rbp+32]: output_size
;
; For each hidden neuron j:
;   propagated = sum over i of (delta_out[i] * w_output[j*output_size + i])
;   delta_j = propagated * sigmoid_deriv(hidden_out[j])
;   grad_b[j] += delta_j
;   grad_w[k*hidden_size + j] += delta_j * input[k]   for each k
;
; Accumulates into grad buffers.
```

**Step 3: Commit**

```bash
git add src/nn/backward.asm
git commit -m "feat: add generalized backward pass for MNIST"
```

---

### Task 8: Weight Update Module

**Files:**
- Create: `src/nn/update.asm`

Port from nasmlearnsimple. Add batch averaging helper.

**Step 1: Port update_weights** — identical to nasmlearnsimple

**Step 2: Add zero_buffer and scale_buffer helpers**

```nasm
; zero_buffer(rdi: *buf, rsi: count)
;   Sets count doubles to 0.0. Leaf function.

; scale_buffer(rdi: *buf, rsi: count, xmm0: scale)
;   Multiplies each of count doubles by scale. Leaf function.
;   Used to divide accumulated gradients by batch_size.
```

**Step 3: Commit**

```bash
git add src/nn/update.asm
git commit -m "feat: add weight update with batch helpers"
```

---

### Task 9: Timing Module

**Files:**
- Create: `src/timing/clock.asm`

Port from nasmlearnsimple. Adapt stats for epoch timing instead of trial timing.

**Step 1: Port clock.asm** — Mostly identical, adjust messages for training context.

**Step 2: Commit**

```bash
git add src/timing/clock.asm
git commit -m "feat: add timing module"
```

---

### Task 10: Main Module — Training Loop

**Files:**
- Create: `src/main.asm`

The heart of the program. Orchestrates everything.

**Step 1: Implement data loading section**

```nasm
_start:
    ; Print title
    ; Load MNIST training data (images + labels)
    ; Load MNIST test data (images + labels)
    ; If any load fails, print error and exit
```

**Step 2: Implement weight initialization**

```nasm
; init_weights:
;   Use Xavier initialization: range [-sqrt(6/(fan_in+fan_out)), +sqrt(...)]
;   For hidden: fan_in=784, fan_out=32 -> range ~[-0.0857, 0.0857]
;   For output: fan_in=32, fan_out=10 -> range ~[-0.378, 0.378]
;   LCG PRNG seeded from RDTSC (same as nasmlearnsimple)
```

**Step 3: Implement training epoch loop**

```nasm
; epoch_loop (30 epochs):
;   shuffle training indices (Fisher-Yates)
;   batch_loop (60000/32 = 1875 batches per epoch):
;     zero gradient accumulators
;     sample_loop (32 samples per batch):
;       forward_sigmoid(image, w_hidden, b_hidden, hidden_out, 784, 32)
;       forward_linear(hidden_out, w_output, b_output, raw_output, 32, 10)
;       softmax(raw_output, softmax_out, 10)
;       compute loss: -ln(softmax_out[true_class])
;       backward_output_softmax(...)
;       backward_hidden_sigmoid(...)
;       track correct predictions (argmax of softmax_out == label)
;     end sample_loop
;     scale gradients by 1/BATCH_SIZE
;     update_weights for all 4 parameter groups
;   end batch_loop
;   print epoch stats (loss, accuracy)
; end epoch_loop
```

**Step 4: Implement test evaluation**

```nasm
; test_eval:
;   Loop over 10000 test images
;   Forward pass each, find argmax of softmax output
;   Compare to true label, count correct
;   Track per-digit correct/total counts
;   Print overall accuracy and per-digit breakdown
```

**Step 5: Commit**

```bash
git add src/main.asm
git commit -m "feat: add main training loop with MNIST evaluation"
```

---

### Task 11: Build, Download Data, Test End-to-End

**Step 1: Download MNIST data**

```bash
chmod +x scripts/download_mnist.sh
./scripts/download_mnist.sh
```

**Step 2: Build**

```bash
make clean && make
```

**Step 3: Run**

```bash
./build/mnistlearn
```

**Expected output pattern:**
```
=== NASM Learn Complex ===
Loading MNIST training data...
Loading MNIST test data...
Training 784-32-10 network...
Epoch  1/30 | Loss: X.XXXX | Accuracy: XX.XX%
...
Epoch 30/30 | Loss: X.XXXX | Accuracy: XX.XX%

--- Test Results ---
Overall accuracy: XX.XX% (XXXX/10000)
Per-digit accuracy:
  0: XX.X%  1: XX.X%  ...
```

**Step 4: Debug any issues, iterate**

**Step 5: Commit final working version**

```bash
git add -A
git commit -m "feat: complete MNIST digit recognition neural network"
```

---

### Task 12: README and Polish

**Files:**
- Create: `README.md`

**Step 1: Write README with project description, build instructions, sample output**

**Step 2: Final commit**

```bash
git add README.md
git commit -m "docs: add README"
```
