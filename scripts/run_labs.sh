#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

echo "== foundation: C++ memory layout =="
g++ -O2 -std=c++17 labs/foundation/memory_layout.cpp -o labs/foundation/memory_layout
./labs/foundation/memory_layout

echo
echo "== foundation: PyTorch labs =="
python3 labs/foundation/tensor_bytes.py
echo
python3 labs/foundation/train_vs_infer.py
echo
python3 labs/foundation/prefill_vs_decode.py

echo
echo "== inference labs =="
python3 labs/inference/kv_cache_bytes.py
echo
python3 labs/inference/continuous_batching_sim.py

echo
echo "== training labs =="
python3 labs/training/pipeline_bubble.py
echo
python3 labs/training/data_parallel_sim.py

echo
echo "All labs finished."
