# NASM Learn Complex — MNIST Neural Network Design

## Overview

Pure NASM x86-64 neural network that recognizes handwritten digits (0-9) from
the MNIST dataset. No C code — 100% assembly with Linux syscalls for I/O and
file parsing. Based on architecture patterns from nasmlearnsimple (XOR network).

## Network Architecture

- **Topology:** 784-32-10 (input → hidden → output)
- **Hidden activation:** Sigmoid (σ(x) = 1/(1+e^(-x)))
- **Output activation:** Softmax (probability distribution over 10 classes)
- **Loss function:** Cross-entropy: L = -Σ target[i] * ln(output[i])
- **Parameters:** 784×32 + 32 biases + 32×10 + 10 biases = 25,492 total

## Training Strategy

- **Optimizer:** Mini-batch SGD, batch size 32
- **Learning rate:** 0.1 (tunable)
- **Epochs:** 30
- **Dataset:** Full MNIST (60K train, 10K test)
- **Gradient flow:** Accumulate gradients over batch, divide by batch_size, update

### Backward Pass Gradients

**Output layer (softmax + cross-entropy):**
- delta_output[i] = output[i] - target[i]  (one-hot target)
- grad_w_out[j][i] = delta_output[i] * hidden_out[j]
- grad_b_out[i] = delta_output[i]

**Hidden layer (sigmoid):**
- propagated[j] = Σ_i (delta_output[i] * w_output[j][i])
- delta_hidden[j] = propagated[j] * sigmoid_deriv(hidden_out[j])
- grad_w_hid[k][j] = delta_hidden[j] * input[k]
- grad_b_hid[j] = delta_hidden[j]

## Data Pipeline

### MNIST IDX Format

**Image file header (16 bytes):**
- Bytes 0-3: magic number 0x00000803
- Bytes 4-7: number of images (big-endian uint32)
- Bytes 8-11: number of rows (28)
- Bytes 12-15: number of columns (28)
- Bytes 16+: pixel data (unsigned bytes 0-255, row-major)

**Label file header (8 bytes):**
- Bytes 0-3: magic number 0x00000801
- Bytes 4-7: number of labels (big-endian uint32)
- Bytes 8+: label data (unsigned bytes 0-9)

### Runtime Processing

1. Open files via sys_open (syscall 2)
2. Read entire file via sys_read (syscall 0)
3. Parse headers (big-endian → little-endian via bswap)
4. Normalize pixels: double_val = byte_val / 255.0
5. One-hot encode labels: label 3 → [0,0,0,1,0,0,0,0,0,0] as doubles
6. Store in .bss buffers

### Memory Layout

- train_images: 60000 × 784 × 8 = 376,320,000 bytes (~359 MB)
- train_labels: 60000 × 10 × 8 = 4,800,000 bytes (~4.6 MB)
- test_images:  10000 × 784 × 8 = 62,720,000 bytes (~60 MB)
- test_labels:  10000 × 10 × 8 = 800,000 bytes (~0.8 MB)
- Weights + biases: 25,492 × 8 = 203,936 bytes (~199 KB)
- Gradient accumulators: 25,492 × 8 = 203,936 bytes (~199 KB)
- Total: ~425 MB

## Output Format

### Per-Epoch (during training)
```
Epoch  1/30 | Loss: 0.8234 | Accuracy: 78.42%
Epoch  2/30 | Loss: 0.4521 | Accuracy: 88.13%
...
Epoch 30/30 | Loss: 0.1234 | Accuracy: 96.52%
```

### Final Test Evaluation
```
--- Test Results ---
Overall accuracy: 96.31% (9631/10000)

Per-digit accuracy:
  0: 98.2%  1: 98.5%  2: 95.1%  3: 95.8%  4: 96.0%
  5: 94.7%  6: 97.1%  7: 95.9%  8: 94.3%  9: 95.4%
```

### Timing
```
--- Timing ---
Total training: 42.315 s
Average epoch:  1.411 s
```

## File Structure

```
nasm-learn-complex/
├── Makefile
├── README.md
├── include/
│   └── constants.inc         # dimensions, hyperparams, syscalls
├── src/
│   ├── main.asm              # entry point, training loop, evaluation
│   ├── math/
│   │   ├── exp.asm           # e^x via range reduction (from simple)
│   │   ├── sigmoid.asm       # sigmoid + derivative (from simple)
│   │   └── softmax.asm       # softmax over N outputs (NEW)
│   ├── nn/
│   │   ├── forward.asm       # dense layer forward pass (generalized)
│   │   ├── backward.asm      # backprop for both layers (NEW)
│   │   └── update.asm        # SGD weight update (from simple)
│   ├── data/
│   │   └── mnist.asm         # IDX file parser + normalization (NEW)
│   ├── io/
│   │   ├── print.asm         # print routines (extended)
│   │   └── string.asm        # double-to-ASCII (from simple)
│   └── timing/
│       └── clock.asm         # wall-clock timing (from simple)
└── data/                     # MNIST files (gitignored)
    ├── train-images-idx3-ubyte
    ├── train-labels-idx1-ubyte
    ├── t10k-images-idx3-ubyte
    └── t10k-labels-idx1-ubyte
```

## Key Implementation Notes

### Conventions (carried from nasmlearnsimple)
- All floats are IEEE 754 double-precision (64-bit), scalar SSE2
- Matrices in row-major order
- `default rel` in every .asm file (RIP-relative addressing)
- SysV AMD64 ABI: args in rdi,rsi,rdx,rcx,r8,r9; return in rax/xmm0
- Callee-saved regs (rbx, r12-r15) for loop state
- 16-byte stack alignment before every call
- No libc — raw Linux syscalls only

### New Patterns Needed
- **Softmax:** exp each of 10 values, sum, divide each by sum
  - Numerical stability: subtract max(outputs) before exp
- **Cross-entropy loss:** -Σ target[i] * ln(output[i])
  - Only the true class contributes (one-hot), so: -ln(output[true_class])
- **Batch gradient accumulation:** zero buffer, accumulate, divide by 32
- **File I/O:** sys_open/sys_read/sys_close with error checking
- **Big-endian parsing:** bswap for IDX header fields
- **Byte-to-double normalization:** cvtsi2sd then divsd by 255.0
- **Natural log:** needed for cross-entropy (new math routine)

### Syscall Numbers
- sys_read = 0
- sys_write = 1
- sys_open = 2
- sys_close = 3
- sys_exit = 60
- sys_clock_gettime = 228
