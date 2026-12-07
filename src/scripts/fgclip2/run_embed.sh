#!/usr/bin/env bash
# FG-CLIP 2 index pipeline. Spawns *new* containers from the opencubee_2 image.
# Does not pip on the host. Does not exec-install into the live opencubee_2 shell.
set -euo pipefail

REPO="/workingspace_aiclub/WorkingSpace/Personal/nguyenmv/Opencubee2_HCMAI25/repo/pad/Opencubee2"
JOB="${JOB:-beit3_096_filtered}"
IMAGE_DIR="${IMAGE_DIR:-/workingspace_aiclub/WorkingSpace/Personal/nguyenmv/Opencubee2_HCMAI25/results/keyframes/${JOB}}"
OUT="${OUT:-${REPO}/storage/fgclip2/outgoing/${JOB}}"
DEPS="${REPO}/storage/fgclip2/pydeps"
HF_HOME_DIR="${REPO}/storage/fgclip2/hf_home"
MODEL="${MODEL:-/workingspace_aiclub/WorkingSpace/Personal/nguyenmv/Opencubee2_HCMAI25/Opencubee2/models/fg-clip2-large}"
CONTAINER="${CONTAINER:-opencubee_2}"
IMAGE="$(docker inspect -f '{{.Config.Image}}' "$CONTAINER")"
NUM_WORKERS="${NUM_WORKERS:-}"
GPU_IDS="${GPU_IDS:-}"
COLLECTION="${COLLECTION:-fgclip2}"
QDRANT_HOST="${QDRANT_HOST:-127.0.0.1}"
QDRANT_PORT="${QDRANT_PORT:-6333}"

mkdir -p "$OUT" "$DEPS" "$HF_HOME_DIR" "$MODEL"

if docker exec "$CONTAINER" python3 -c 'import sys' >/dev/null 2>&1; then
  PY=python3
else
  PY=python
fi

mount_args=(
  -e HOME=/tmp
  -e HF_HOME=/work/storage/fgclip2/hf_home
  -e HUGGINGFACE_HUB_CACHE=/work/storage/fgclip2/hf_home
  -e PYTHONPATH=/work/storage/fgclip2/pydeps:/work
  -e PYTHONUNBUFFERED=1
  -v "$REPO":/work
  -v "$MODEL":/model:ro
  -v "$IMAGE_DIR":/keyframes:ro
  -w /work
  --entrypoint ""
)

has_weights() {
  compgen -G "$MODEL/*.safetensors" >/dev/null
}

list_gpus() {
  if [[ -n "$GPU_IDS" ]]; then
    echo "$GPU_IDS" | tr ',' '\n' | sed '/^$/d'
    return
  fi
  nvidia-smi -L | sed -n 's/^GPU \([0-9]*\):.*/\1/p'
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  plan)
    echo "JOB=$JOB IMAGE_DIR=$IMAGE_DIR"
    python3 "$REPO/src/scripts/fgclip2/index_fgclip2.py" \
      --image-dir "$IMAGE_DIR" \
      --out-dir "$OUT" \
      --num-workers "${NUM_WORKERS:-$(list_gpus | wc -w)}" \
      --plan-only
    ;;
  setup)
    echo "image=$IMAGE"
    echo "pip -> $DEPS  (throwaway; torch 2.4.1+cu121 + torchvision, not the image torch 2.1)"
    # pydeps is written as root by pip in the container; host rm -rf fails.
    docker run --rm --network bridge "${mount_args[@]}" "$IMAGE" \
      rm -rf /work/storage/fgclip2/pydeps
    mkdir -p "$DEPS"
    docker run --rm --network bridge "${mount_args[@]}" "$IMAGE" \
      "$PY" -m pip install --disable-pip-version-check \
      --target /work/storage/fgclip2/pydeps \
      "numpy>=1.24,<2"
    docker run --rm --network bridge "${mount_args[@]}" "$IMAGE" \
      "$PY" -m pip install --disable-pip-version-check \
      --target /work/storage/fgclip2/pydeps \
      --ignore-installed \
      --index-url https://download.pytorch.org/whl/cu121 \
      torch==2.4.1 torchvision==0.19.1
    # torchvision may pull numpy 2; pin back for torch 2.4
    docker run --rm --network bridge "${mount_args[@]}" "$IMAGE" \
      "$PY" -m pip install --disable-pip-version-check \
      --target /work/storage/fgclip2/pydeps \
      --force-reinstall \
      "numpy>=1.24,<2"
    docker run --rm --network bridge "${mount_args[@]}" "$IMAGE" \
      "$PY" -m pip install --disable-pip-version-check \
      --target /work/storage/fgclip2/pydeps \
      "transformers>=4.51.0,<4.58" huggingface_hub pillow qdrant_client
    if has_weights; then
      echo "weights already present at $MODEL — skip download"
    else
      echo "weights missing at $MODEL — download needs a writable MODEL path"
      echo "Point MODEL at a folder you own, or copy the existing fg-clip2-large tree." >&2
      exit 1
    fi
    echo "setup done"
    ;;
  smoke)
    gpu="${GPU_IDS%%,*}"
    gpu="${gpu:-0}"
    echo "smoke GPU $gpu image=$IMAGE"
    docker run --rm --gpus "device=${gpu}" \
      -e CUDA_VISIBLE_DEVICES=0 \
      "${mount_args[@]}" "$IMAGE" \
      "$PY" /work/src/scripts/fgclip2/smoke_fgclip2.py
    ;;
  start)
    mapfile -t gpus < <(list_gpus)
    n=${#gpus[@]}
    if [[ -n "$NUM_WORKERS" ]]; then
      n="$NUM_WORKERS"
    fi
    if [[ "$n" -lt 1 ]]; then
      echo "No GPUs found. Set GPU_IDS=0,1,..." >&2
      exit 1
    fi
    if [[ "$n" -gt ${#gpus[@]} ]]; then
      echo "NUM_WORKERS=$n but GPU_IDS has ${#gpus[@]} ids: ${gpus[*]}" >&2
      exit 1
    fi
    for gpu in "${gpus[@]:0:n}"; do
      if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
        echo "Bad GPU id '$gpu'. Use comma-separated indices, e.g. GPU_IDS=0,1" >&2
        exit 1
      fi
    done
    echo "JOB=$JOB image=$IMAGE workers=$n gpus=${gpus[*]:0:n}"
    echo "IMAGE_DIR=$IMAGE_DIR"
    echo "OUT=$OUT"
    if ! has_weights; then
      echo "Missing $MODEL/*.safetensors — run: $0 setup" >&2
      exit 1
    fi
    for i in $(seq 0 $((n - 1))); do
      gpu="${gpus[$i]}"
      name="fgclip2-embed-${JOB}-w$(printf '%02d' "$i")"
      docker rm -f "$name" >/dev/null 2>&1 || true
      echo "starting worker $i on GPU $gpu ($name)"
      docker run -d --name "$name" --gpus "device=${gpu}" \
        -e CUDA_VISIBLE_DEVICES=0 \
        "${mount_args[@]}" "$IMAGE" \
        "$PY" /work/src/scripts/fgclip2/index_fgclip2.py \
        --image-dir /keyframes \
        --out-dir "/work/storage/fgclip2/outgoing/${JOB}" \
        --model-path /model \
        --worker-id "$i" \
        --num-workers "$n" \
        --device cuda:0 >/dev/null
    done
    echo
    echo "JOB=$JOB OUT=$OUT"
    python3 - <<PY
from pathlib import Path
root = Path("${OUT}")
if not root.exists():
    print("no output yet")
    raise SystemExit
for w in sorted(root.glob("worker-*")):
    if not w.is_dir():
        continue
    done = w / "done.txt"
    n = sum(1 for _ in done.open()) if done.is_file() else 0
    shards = len(list((w / "shards").glob("shard-*.npz"))) if (w / "shards").is_dir() else 0
    print(f"{w.name}: done={n} shards={shards}")
PY
    docker ps --filter "name=fgclip2-embed-${JOB}-w" --format 'table {{.Names}}\t{{.Status}}'
    echo
    echo "Containers keep running in the background. Optional live log:"
    echo "  docker logs -f fgclip2-embed-${JOB}-w00"
    echo "Later: $0 status   |   $0 stop"
    ;;
  status)
    echo "JOB=$JOB OUT=$OUT"
    python3 - <<PY
from pathlib import Path
root = Path("${OUT}")
if not root.exists():
    print("no output yet")
    raise SystemExit
for w in sorted(root.glob("worker-*")):
    if not w.is_dir():
        continue
    done = w / "done.txt"
    n = sum(1 for _ in done.open()) if done.is_file() else 0
    shards = len(list((w / "shards").glob("shard-*.npz"))) if (w / "shards").is_dir() else 0
    print(f"{w.name}: done={n} shards={shards}")
PY
    docker ps --filter "name=fgclip2-embed-${JOB}-w" --format 'table {{.Names}}\t{{.Status}}'
    ;;
  stop)
    docker ps -aq --filter "name=fgclip2-embed-${JOB}-w" | xargs -r docker rm -f
    echo "stopped job=$JOB"
    ;;
  import)
    extra=()
    if [[ "${RECREATE:-}" == "1" ]]; then
      extra+=(--recreate)
    fi
    echo "JOB=$JOB OUT=$OUT collection=$COLLECTION recreate=${RECREATE:-0}"
    docker run --rm --network host "${mount_args[@]}" "$IMAGE" \
      "$PY" /work/src/scripts/fgclip2/import_qdrant.py \
      --out-dir "/work/storage/fgclip2/outgoing/${JOB}" \
      --collection "$COLLECTION" \
      --host "$QDRANT_HOST" \
      --port "$QDRANT_PORT" \
      "${extra[@]}"
    ;;
  *)
    cat <<EOF
Usage: $0 {plan|setup|smoke|start|status|stop|import}

Env (reuse for a new keyframe folder by changing JOB / IMAGE_DIR):
  JOB=beit3_096_filtered
  IMAGE_DIR=.../results/keyframes/\$JOB
  OUT=$REPO/storage/fgclip2/outgoing/\$JOB
  MODEL=.../Opencubee2/models/fg-clip2-large
  NUM_WORKERS=4 GPU_IDS=0,1,2,3
  COLLECTION=fgclip2 QDRANT_HOST=127.0.0.1 QDRANT_PORT=6333
  RECREATE=1   # only with import: wipe collection first
  CONTAINER=opencubee_2

See src/scripts/fgclip2/RUN.md
EOF
    ;;
esac
