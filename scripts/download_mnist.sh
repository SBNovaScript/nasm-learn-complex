#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026-present Steven Baumann
# https://github.com/SBNovaScript/nasm-learn-complex
#
# Downloads MNIST dataset files
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$SCRIPT_DIR/../data"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"
BASE="https://storage.googleapis.com/cvdf-datasets/mnist"
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz \
         t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
    UNZIPPED="${f%.gz}"
    if [ ! -f "$UNZIPPED" ]; then
        echo "Downloading $f..."
        curl -O "$BASE/$f"
        gunzip "$f"
    else
        echo "$UNZIPPED already exists, skipping."
    fi
done
echo "MNIST data ready in $DATA_DIR/"
