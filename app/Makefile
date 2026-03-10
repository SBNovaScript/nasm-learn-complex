# app/Makefile — Build MNIST inference server
# Links C server with NASM neural network objects

NASM      = nasm
CC        = gcc
NASM_FLAGS = -f elf64 -g -F dwarf -I ../include/
CFLAGS    = -O2 -Wall -Wextra
LDFLAGS   =

# NASM sources needed for inference
NASM_SRCS = ../src/math/dot.asm \
            ../src/math/exp.asm \
            ../src/math/sigmoid.asm \
            ../src/math/softmax.asm \
            ../src/nn/forward.asm

NASM_OBJS = $(patsubst ../src/%.asm,build/%.o,$(NASM_SRCS))
C_OBJ     = build/server.o
TARGET    = build/server

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(NASM_OBJS) $(C_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

build/%.o: ../src/%.asm | build_dirs
	$(NASM) $(NASM_FLAGS) -o $@ $<

build/server.o: server.c | build_dirs
	$(CC) $(CFLAGS) -c -o $@ $<

build_dirs:
	@mkdir -p build/math build/nn

run: $(TARGET)
	cd .. && app/build/server

clean:
	rm -rf build
