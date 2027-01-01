#!/usr/bin/env bash
# UniGameAI End-to-End Training & Zero-Shot Evaluation Pipeline
#
# Modes:
#   dev-cpu         Local CPU end-to-end closed-loop validation (~1.24M tiny UniCardLM,
#                   includes Fuzzer generation, preflight, offline record, R-NaD train,
#                   checkpoint resume check, and Zero-Shot IS-MCTS evaluation).
#   single-gpu      Single-GPU production training (~21.26M base UniCardLM, 24GB+ VRAM, BF16 AMP).
#   single-gpu-8gb  Consumer 8GB single-GPU training (~21.26M base + gradient_checkpointing,
#                   validated on RTX 5060 8GB at ~3.53 GiB reserved VRAM, full seq=2048).
#   multi-gpu       Multi-GPU DDP production training (~27.85M large UniCardLM via torchrun).
#   preflight-only  Check/build VM cdylib, generate/inspect Fuzzer corpora, and run preflight.
#
# Usage:
#   ./scripts/run_training_pipeline.sh dev-cpu [--run-dir DIR] [OPTIONS]
#   ./scripts/run_training_pipeline.sh single-gpu [--run-dir DIR] [OPTIONS]
#   ./scripts/run_training_pipeline.sh multi-gpu [--gpus 4] [--run-dir DIR] [OPTIONS]
#   ./scripts/run_training_pipeline.sh preflight-only [--config FILE] [--run-dir DIR]

set -euo pipefail

export CI=1
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

usage() {
  cat <<'EOF'
UniGameAI End-to-End Training & Zero-Shot Evaluation Pipeline

Usage:
  ./scripts/run_training_pipeline.sh <mode> [options]

Modes:
  dev-cpu          Local CPU full closed-loop pipeline (tiny ~1.24M + resume + Zero-Shot eval)
  single-gpu       Single-GPU production training (base ~21.26M, 24GB+ VRAM, BF16 AMP)
  single-gpu-8gb   Consumer 8GB single-GPU training (base ~21.26M + grad checkpointing, RTX 5060)
  multi-gpu        Multi-GPU DDP production training (large ~27.85M via torchrun)
  preflight-only   Build VM if missing + generate/inspect Fuzzer corpora + run preflight only

Options:
  --run-dir DIR              Root output directory for corpora, offline shards, checkpoints, reports
  --config FILE              Override YAML config file path
  --gpus N                   Number of GPUs per node for multi-gpu mode (default: 4)
  --resume PATH              Initial checkpoint path to resume training from
  --steps N                  Override optim.total_steps for Stage-4 training
  --resume-extra-steps N     Extra incremental steps for dev-cpu resume verification (default: 10)
  --fuzzer-train-count N     Number of train-split Fuzzer rules to generate
  --fuzzer-eval-count N      Number of disjoint eval_holdout Fuzzer rules to generate
  --offline-steps N          Number of async env steps for Stage-3 offline replay recording
  --eval-games LIST          Comma-separated canonical games for Stage-6 eval
                             (default: doudizhu_54,mahjong_136,texas_holdem_nlh_52)
  --eval-episodes N          Duplicate-deal episodes per rule for Stage-6 eval (default: 1)
  --eval-hard-timeout SEC    Hard timeout (seconds) for Anytime IS-MCTS eval
  --skip-eval                Skip Stage-6 Zero-Shot IS-MCTS evaluation
  --skip-resume-check        Skip Stage-5 incremental resume verification in dev-cpu mode
  -h, --help                 Show this help message and exit
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

case "${1}" in
  -h|--help)
    usage
    exit 0
    ;;
  dev-cpu|single-gpu|single-gpu-8gb|multi-gpu|preflight-only)
    MODE="${1}"
    shift
    ;;
  *)
    echo "[ERROR] Unknown mode: ${1}" >&2
    usage >&2
    exit 2
    ;;
esac

# Mode-specific defaults
CONFIG_PATH=""
RUN_DIR=""
NUM_GPUS=4
RESUME_PATH=""
STEPS_OVERRIDE=""
RESUME_EXTRA_STEPS=10
FUZZER_TRAIN_COUNT=""
FUZZER_EVAL_COUNT=""
OFFLINE_STEPS=""
EVAL_GAMES="doudizhu_54,mahjong_136,texas_holdem_nlh_52"
EVAL_EPISODES=1
EVAL_HARD_TIMEOUT=""
EVAL_L2_BUDGET=""
EVAL_L3_BUDGET=""
EVAL_W_L2=""
EVAL_W_L3=""
EVAL_L2_MAX_SIMS=""
EVAL_L3_MAX_SIMS=""
EVAL_DEVICE="auto"
SKIP_EVAL=0
SKIP_RESUME_CHECK=0

case "${MODE}" in
  dev-cpu)
    CONFIG_PATH="configs/train_dev_cpu.yaml"
    RUN_DIR=".tmp/scratch/pipeline_dev_cpu"
    FUZZER_TRAIN_COUNT=6
    FUZZER_EVAL_COUNT=4
    OFFLINE_STEPS=32
    EVAL_HARD_TIMEOUT="1.5"
    EVAL_L2_BUDGET="0.15"
    EVAL_L3_BUDGET="0.30"
    EVAL_W_L2=8
    EVAL_W_L3=16
    EVAL_L2_MAX_SIMS=128
    EVAL_L3_MAX_SIMS=256
    EVAL_DEVICE="cpu"
    ;;
  single-gpu)
    CONFIG_PATH="configs/train_single_gpu_20m.yaml"
    RUN_DIR=".tmp/scratch/pipeline_single_gpu_20m"
    FUZZER_TRAIN_COUNT=64
    FUZZER_EVAL_COUNT=8
    OFFLINE_STEPS=128
    EVAL_HARD_TIMEOUT="7.5"
    EVAL_L2_BUDGET="1.5"
    EVAL_L3_BUDGET="5.0"
    EVAL_W_L2=32
    EVAL_W_L3=64
    EVAL_L2_MAX_SIMS=4000
    EVAL_L3_MAX_SIMS=15000
    EVAL_DEVICE="auto"
    ;;
  single-gpu-8gb)
    CONFIG_PATH="configs/train_rtx5060_8gb_20m.yaml"
    RUN_DIR=".tmp/scratch/pipeline_rtx5060_8gb_20m"
    FUZZER_TRAIN_COUNT=32
    FUZZER_EVAL_COUNT=8
    OFFLINE_STEPS=64
    EVAL_HARD_TIMEOUT="7.5"
    EVAL_L2_BUDGET="1.5"
    EVAL_L3_BUDGET="5.0"
    EVAL_W_L2=32
    EVAL_W_L3=64
    EVAL_L2_MAX_SIMS=4000
    EVAL_L3_MAX_SIMS=15000
    EVAL_DEVICE="auto"
    ;;
  multi-gpu)
    CONFIG_PATH="configs/train_multi_gpu_30m.yaml"
    RUN_DIR=".tmp/scratch/pipeline_multi_gpu_30m"
    FUZZER_TRAIN_COUNT=128
    FUZZER_EVAL_COUNT=8
    OFFLINE_STEPS=128
    EVAL_HARD_TIMEOUT="7.5"
    EVAL_L2_BUDGET="1.5"
    EVAL_L3_BUDGET="5.0"
    EVAL_W_L2=32
    EVAL_W_L3=64
    EVAL_L2_MAX_SIMS=4000
    EVAL_L3_MAX_SIMS=15000
    EVAL_DEVICE="auto"
    ;;
  preflight-only)
    CONFIG_PATH="configs/train_dev_cpu.yaml"
    RUN_DIR=".tmp/scratch/pipeline_preflight"
    FUZZER_TRAIN_COUNT=6
    FUZZER_EVAL_COUNT=4
    OFFLINE_STEPS=0
    SKIP_EVAL=1
    SKIP_RESUME_CHECK=1
    ;;
esac

# Parse CLI flags
while [[ $# -gt 0 ]]; do
  case "${1}" in
    --run-dir)
      RUN_DIR="${2}"
      shift 2
      ;;
    --config)
      CONFIG_PATH="${2}"
      shift 2
      ;;
    --gpus)
      NUM_GPUS="${2}"
      shift 2
      ;;
    --resume)
      RESUME_PATH="${2}"
      shift 2
      ;;
    --steps)
      STEPS_OVERRIDE="${2}"
      shift 2
      ;;
    --resume-extra-steps)
      RESUME_EXTRA_STEPS="${2}"
      shift 2
      ;;
    --fuzzer-train-count)
      FUZZER_TRAIN_COUNT="${2}"
      shift 2
      ;;
    --fuzzer-eval-count)
      FUZZER_EVAL_COUNT="${2}"
      shift 2
      ;;
    --offline-steps)
      OFFLINE_STEPS="${2}"
      shift 2
      ;;
    --eval-games)
      EVAL_GAMES="${2}"
      shift 2
      ;;
    --eval-episodes)
      EVAL_EPISODES="${2}"
      shift 2
      ;;
    --eval-hard-timeout)
      EVAL_HARD_TIMEOUT="${2}"
      shift 2
      ;;
    --skip-eval)
      SKIP_EVAL=1
      shift
      ;;
    --skip-resume-check)
      SKIP_RESUME_CHECK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: ${1}" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "[ERROR] Config file not found: ${CONFIG_PATH}" >&2
  exit 1
fi

FUZZER_TRAIN_DIR="${RUN_DIR}/fuzzer_train"
FUZZER_EVAL_DIR="${RUN_DIR}/fuzzer_eval_holdout"
OFFLINE_DIR="${RUN_DIR}/offline_replay"
CKPT_DIR="${RUN_DIR}/checkpoints"
PREFLIGHT_JSON="${RUN_DIR}/preflight_report.json"
EVAL_JSON="${RUN_DIR}/eval_report.json"

mkdir -p "${RUN_DIR}" "${CKPT_DIR}"

log_stage() {
  echo ""
  echo "========================================================================"
  echo "[UniGameAI Pipeline | ${MODE}] ${1}"
  echo "========================================================================"
}

log_stage "Configuration Summary"
echo "  repo_root:          ${REPO_ROOT}"
echo "  mode:               ${MODE}"
echo "  config:             ${CONFIG_PATH}"
echo "  run_dir:            ${RUN_DIR}"
echo "  fuzzer_train_dir:   ${FUZZER_TRAIN_DIR} (count=${FUZZER_TRAIN_COUNT})"
echo "  fuzzer_eval_dir:    ${FUZZER_EVAL_DIR} (count=${FUZZER_EVAL_COUNT})"
echo "  offline_dir:        ${OFFLINE_DIR} (steps=${OFFLINE_STEPS})"
echo "  checkpoints_dir:    ${CKPT_DIR}"
if [[ "${MODE}" == "multi-gpu" ]]; then
  echo "  num_gpus:           ${NUM_GPUS}"
fi

# ----------------------------------------------------------------------------
# Stage 0: Ensure unigame-vm release shared library exists
# ----------------------------------------------------------------------------
log_stage "Stage 0: Checking unigame-vm Release Shared Library"
VM_SO_PATH="${REPO_ROOT}/vm/target/release/libunigame_vm.so"
if [[ ! -f "${VM_SO_PATH}" ]]; then
  echo "libunigame_vm.so missing; building release library via cargo..."
  (cd "${REPO_ROOT}/vm" && cargo build --release --lib)
else
  echo "Found existing libunigame_vm.so ($(stat -c%s "${VM_SO_PATH}") bytes)"
fi

# ----------------------------------------------------------------------------
# Stage 1: Generate & inspect strictly disjoint train + eval_holdout Fuzzer corpora
# ----------------------------------------------------------------------------
log_stage "Stage 1: Generating & Inspecting Disjoint .ugbc v2 Fuzzer Corpora"

if [[ -f "${FUZZER_TRAIN_DIR}/manifest.json" ]]; then
  echo "Reusing existing train Fuzzer corpus at ${FUZZER_TRAIN_DIR}"
else
  uv run python -m fuzzer.cli generate \
    --count "${FUZZER_TRAIN_COUNT}" \
    --split train \
    --seed 20270101 \
    --out "${FUZZER_TRAIN_DIR}"
fi
uv run python -m fuzzer.cli inspect --dir "${FUZZER_TRAIN_DIR}" --steps 8 --batch-size 8

if [[ -f "${FUZZER_EVAL_DIR}/manifest.json" ]]; then
  echo "Reusing existing eval_holdout Fuzzer corpus at ${FUZZER_EVAL_DIR}"
else
  uv run python -m fuzzer.cli generate \
    --count "${FUZZER_EVAL_COUNT}" \
    --split eval_holdout \
    --seed 20270501 \
    --exclude-dir "${FUZZER_TRAIN_DIR}" \
    --out "${FUZZER_EVAL_DIR}"
fi
uv run python -m fuzzer.cli inspect --dir "${FUZZER_EVAL_DIR}" --steps 8 --batch-size 8

# Verify strict checksum64 disjointness between train and eval_holdout manifests
uv run python -c '
import json, sys
from pathlib import Path
t = {int(r["checksum64"]) for r in json.loads(Path(sys.argv[1]).read_text())["rules"]}
e = {int(r["checksum64"]) for r in json.loads(Path(sys.argv[2]).read_text())["rules"]}
overlap = t & e
print(f"[Fuzzer Isolation Check] train={len(t)} eval_holdout={len(e)} overlap={len(overlap)}")
assert len(overlap) == 0, f"Checksum leak detected: {overlap}"
' "${FUZZER_TRAIN_DIR}/manifest.json" "${FUZZER_EVAL_DIR}/manifest.json"

# Common train.cli overrides pointing to RUN_DIR
COMMON_OVERRIDES=(
  --override "env.fuzzer_corpus_dir=${FUZZER_TRAIN_DIR}"
  --override "env.fuzzer_pool_size=${FUZZER_TRAIN_COUNT}"
  --override "offline.dir=${OFFLINE_DIR}"
  --override "checkpoint.out_dir=${CKPT_DIR}"
)

# ----------------------------------------------------------------------------
# Stage 2: Preflight check
# ----------------------------------------------------------------------------
log_stage "Stage 2: Running Pre-Training Preflight Gate"
uv run python -m train.cli preflight \
  --config "${CONFIG_PATH}" \
  "${COMMON_OVERRIDES[@]}" \
  --steps 4 \
  | tee "${PREFLIGHT_JSON}"

if [[ "${MODE}" == "preflight-only" ]]; then
  log_stage "Preflight-Only Mode Completed Successfully"
  echo "  preflight_report: ${PREFLIGHT_JSON}"
  exit 0
fi

# ----------------------------------------------------------------------------
# Stage 3: Record Zero Game-ID Offline Replay Shards (Stage-1 Warm-up + 10% Mix)
# ----------------------------------------------------------------------------
log_stage "Stage 3: Recording Offline Replay Trajectory Shards"
if [[ -f "${OFFLINE_DIR}/index.jsonl" ]]; then
  echo "Reusing existing offline replay shards at ${OFFLINE_DIR}"
else
  uv run python -m train.cli record \
    --config "${CONFIG_PATH}" \
    "${COMMON_OVERRIDES[@]}" \
    --out "${OFFLINE_DIR}" \
    --steps "${OFFLINE_STEPS}"
fi

# ----------------------------------------------------------------------------
# Stage 4: Main Multi-Stage R-NaD + OpponentLeague + Live Fuzzer Training
# ----------------------------------------------------------------------------
log_stage "Stage 4: Running R-NaD + OpponentLeague + Live Fuzzer Training"
TRAIN_ARGS=(
  --config "${CONFIG_PATH}"
  "${COMMON_OVERRIDES[@]}"
)
if [[ -n "${RESUME_PATH}" ]]; then
  TRAIN_ARGS+=(--resume "${RESUME_PATH}")
fi
if [[ -n "${STEPS_OVERRIDE}" ]]; then
  TRAIN_ARGS+=(--max-steps "${STEPS_OVERRIDE}")
fi

if [[ "${MODE}" == "multi-gpu" ]]; then
  uv run python -m torch.distributed.run \
    --standalone \
    --nproc_per_node="${NUM_GPUS}" \
    -m train.cli train "${TRAIN_ARGS[@]}"
else
  uv run python -m train.cli train "${TRAIN_ARGS[@]}"
fi

LATEST_CKPT="${CKPT_DIR}/latest.pt"
if [[ ! -f "${LATEST_CKPT}" ]]; then
  echo "[ERROR] Expected checkpoint not found: ${LATEST_CKPT}" >&2
  exit 1
fi

# ----------------------------------------------------------------------------
# Stage 5: Incremental Checkpoint Resume Verification (dev-cpu default)
# ----------------------------------------------------------------------------
if [[ "${MODE}" == "dev-cpu" && "${SKIP_RESUME_CHECK}" -eq 0 ]]; then
  log_stage "Stage 5: Verifying Incremental Checkpoint Resume (+${RESUME_EXTRA_STEPS} steps)"
  CURRENT_STEP="$(uv run python -c '
import sys, torch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(int(ckpt["step"]))
' "${LATEST_CKPT}")"
  RESUME_TARGET_STEP=$((CURRENT_STEP + RESUME_EXTRA_STEPS))
  echo "  Resuming from ${LATEST_CKPT} (step=${CURRENT_STEP}) -> target_step=${RESUME_TARGET_STEP}"

  uv run python -m train.cli train \
    --config "${CONFIG_PATH}" \
    "${COMMON_OVERRIDES[@]}" \
    --resume "${LATEST_CKPT}" \
    --max-steps "${RESUME_TARGET_STEP}"

  RESUMED_STEP="$(uv run python -c '
import sys, torch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(int(ckpt["step"]))
' "${LATEST_CKPT}")"
  echo "  Verified resumed checkpoint step: ${CURRENT_STEP} -> ${RESUMED_STEP}"
  if [[ "${RESUMED_STEP}" -ne "${RESUME_TARGET_STEP}" ]]; then
    echo "[ERROR] Resume step mismatch: expected ${RESUME_TARGET_STEP}, got ${RESUMED_STEP}" >&2
    exit 1
  fi
fi

# ----------------------------------------------------------------------------
# Stage 6: Cross-Game & Zero-Shot Holdout Fuzzer Anytime IS-MCTS Evaluation
# ----------------------------------------------------------------------------
if [[ "${SKIP_EVAL}" -eq 0 ]]; then
  log_stage "Stage 6: Zero-Shot Anytime IS-MCTS Evaluation (Canonical + Holdout Fuzzer)"
  EVAL_CMD=(
    uv run python -m search.cli eval
    --config "${CONFIG_PATH}"
    --checkpoint "${LATEST_CKPT}"
    --agent ismcts
    --opponent random
    --device "${EVAL_DEVICE}"
    --games "${EVAL_GAMES}"
    --holdout-dir "${FUZZER_EVAL_DIR}"
    --episodes "${EVAL_EPISODES}"
    --hard-timeout "${EVAL_HARD_TIMEOUT}"
    --out "${EVAL_JSON}"
  )
  if [[ -n "${EVAL_L2_BUDGET}" ]]; then
    EVAL_CMD+=(--l2-budget "${EVAL_L2_BUDGET}")
  fi
  if [[ -n "${EVAL_L3_BUDGET}" ]]; then
    EVAL_CMD+=(--l3-budget "${EVAL_L3_BUDGET}")
  fi
  if [[ -n "${EVAL_W_L2}" ]]; then
    EVAL_CMD+=(--w-l2 "${EVAL_W_L2}")
  fi
  if [[ -n "${EVAL_W_L3}" ]]; then
    EVAL_CMD+=(--w-l3 "${EVAL_W_L3}")
  fi
  if [[ -n "${EVAL_L2_MAX_SIMS}" ]]; then
    EVAL_CMD+=(--l2-max-sims "${EVAL_L2_MAX_SIMS}")
  fi
  if [[ -n "${EVAL_L3_MAX_SIMS}" ]]; then
    EVAL_CMD+=(--l3-max-sims "${EVAL_L3_MAX_SIMS}")
  fi

  "${EVAL_CMD[@]}"
fi

log_stage "Pipeline Completed Successfully"
echo "  fuzzer_train:       ${FUZZER_TRAIN_DIR}"
echo "  fuzzer_eval_holdout:${FUZZER_EVAL_DIR}"
echo "  preflight_report:   ${PREFLIGHT_JSON}"
echo "  offline_replay:     ${OFFLINE_DIR}"
echo "  latest_checkpoint:  ${LATEST_CKPT}"
echo "  metrics_jsonl:      ${CKPT_DIR}/metrics.jsonl"
echo "  metrics_csv:        ${CKPT_DIR}/metrics.csv"
if [[ "${SKIP_EVAL}" -eq 0 ]]; then
  echo "  eval_report:        ${EVAL_JSON}"
fi
