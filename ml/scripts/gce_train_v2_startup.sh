#!/usr/bin/env bash
set -euo pipefail

LOG_FILE="/var/log/imacheck-train.log"
GCS_BUCKET="imacheck-models-gen-lang-client-0686305779"
GCS_OUT="gs://${GCS_BUCKET}/v2.0.0"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== ImaCheck v2.0.0 GCE L4 Trainer Starting ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ==="

# Background log uploader every 30s so progress is visible in GCS
(
  while true; do
    sleep 30
    gcloud storage cp "$LOG_FILE" "${GCS_OUT}/train.log" --quiet >/dev/null 2>&1 || true
  done
) &
LOG_SYNC_PID=$!

cleanup() {
  local exit_code=$?
  echo "=== ImaCheck v2.0.0 Trainer Exiting with code ${exit_code} ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ==="
  kill "$LOG_SYNC_PID" >/dev/null 2>&1 || true
  local state="FAILED"
  if [ "$exit_code" -eq 0 ]; then
    state="SUCCEEDED"
  fi
  printf '{"state":"%s","exitCode":%d,"finishedAt":"%s"}\n' \
    "$state" "$exit_code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > /tmp/_status.json
  gcloud storage cp /tmp/_status.json "${GCS_OUT}/_status.json" --quiet || true
  gcloud storage cp "$LOG_FILE" "${GCS_OUT}/train.log" --quiet || true
  echo "=== Shutting down GPU VM to prevent idle billing ==="
  sleep 5
  shutdown -h now || true
}
trap cleanup EXIT

nvidia-smi

# Find the Deep Learning VM Python with CUDA PyTorch preinstalled
PY=""
for cand in /opt/conda/bin/python3 /opt/conda/bin/python /usr/local/bin/python3 /usr/bin/python3; do
  if [ -x "$cand" ] && "$cand" -c "import torch; assert torch.cuda.is_available(), 'no cuda'" >/dev/null 2>&1; then
    PY="$cand"
    break
  fi
done
if [ -z "$PY" ]; then
  echo "ERROR: Could not locate a Python binary with CUDA-enabled PyTorch."
  which -a python3 python || true
  exit 2
fi

echo "Using CUDA Python: $PY"
"$PY" -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'GPU:', torch.cuda.get_device_name(0), 'BF16:', torch.cuda.is_bf16_supported())"

# Write RUNNING status
printf '{"state":"RUNNING","startedAt":"%s"}\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > /tmp/_status.json
gcloud storage cp /tmp/_status.json "${GCS_OUT}/_status.json" --quiet || true

echo "Installing training dependencies..."
"$PY" -m pip install --no-cache-dir -q \
  timm transformers peft huggingface_hub pyarrow onnx onnxruntime onnxscript pillow scikit-learn google-cloud-storage

echo "Downloading vertex_train_v2.py from GCS..."
gcloud storage cp "gs://${GCS_BUCKET}/scripts/vertex_train_v2.py" /tmp/vertex_train_v2.py --quiet

echo "Launching ImaCheck v2.0.0 Cloud Teacher (SwinV2-Base 88M) + Distilled Students (Lite + Standard)..."
"$PY" -u /tmp/vertex_train_v2.py \
  --gcs-output-dir="${GCS_OUT}" \
  --train-samples=50000 \
  --val-samples=2000 \
  --test-samples=2000 \
  --teacher-epochs=3 \
  --student-epochs=6 \
  --batch-size=64 \
  --num-workers=6
