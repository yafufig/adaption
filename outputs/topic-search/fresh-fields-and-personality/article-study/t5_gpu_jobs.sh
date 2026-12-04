#!/usr/bin/env bash
# Runs on the rented GPU (vast.ai, image vllm/vllm-openai). Inputs uploaded to /workspace/t5:
#   inputs.npz, adapters/<name>/..., adapter_identity_t5_gpu.py, jobs.txt (lines: name base_hf_id [adapter])
# Results: /workspace/t5/out/probs-<name>.npz(.json); log: /workspace/t5/out/jobs.log; DONE marker at the end.
set -uo pipefail
cd /workspace/t5
mkdir -p out models
pip install -q peft hf_transfer >> out/jobs.log 2>&1
export HF_HUB_ENABLE_HF_TRANSFER=1
while read -r name base adapter; do
  [ -z "$name" ] && continue
  [ -f "out/probs-$name.npz.json" ] && continue
  local_base="models/$(basename "$base")"
  [ -d "$local_base" ] || hf download "$base" --local-dir "$local_base" >> out/jobs.log 2>&1
  args=(inputs.npz "$local_base" "out/probs-$name.npz" --name "$name" --workdir /workspace)
  [ -n "${adapter:-}" ] && args+=(--adapter "adapters/$adapter")
  echo "=== $name $(date -u +%FT%TZ)" >> out/jobs.log
  python3 adapter_identity_t5_gpu.py "${args[@]}" >> out/jobs.log 2>&1 || echo "FAILED $name" >> out/jobs.log
done < jobs.txt
touch out/DONE
