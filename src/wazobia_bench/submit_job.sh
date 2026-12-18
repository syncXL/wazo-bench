#!/usr/bin/env bash
set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
SPACE="${SPACE:-nolimitsxl/wazobia-asr-bench}"
RESULTS_BUCKET="${RESULTS_BUCKET:-nolimitsxl/wazobia-asr-bench-results}"
LANGUAGE_CONFIG="${LANGUAGE_CONFIG:-global}"
FLAVOR="${FLAVOR:-h200}"
ORG_NAME="${ORG_NAME:-}"

# Optional: pass a single model as CLI args:
#   HF_TOKEN=hf_... bash scripts/submit_jobs.sh \
#     openai/whisper-large-v3 whisper transformers 16 whisper-large-v3 openai
if [[ $# -ge 4 ]]; then
    MODEL_CONFIGS=("$1 $2 $3 $4 ${5:-$(basename "$1")} ${6:-$(dirname "$1")}")
else
    # Format: "model_id arch backend batch_size source_name source_user"
    MODEL_CONFIGS=(
        "openai/whisper-large-v3       whisper   transformers  16  whisper-large-v3       openai"
        "munasco/eko-stt-v1            whisper   transformers  16  eko-stt-v1             munasco"
        "facebook/mms-1b-all           wav2vec2  transformers  16  mms-1b-all             facebook"
        "ogunlao/SBPN_multilingual_large parakeet nemo         16  SBPN_multilingual_large ogunlao"
    )
fi

NAMESPACE_ARG=""
[[ -n "$ORG_NAME" ]] && NAMESPACE_ARG="--namespace ${ORG_NAME}"

# ── Submit one HF Job per model ──────────────────────────────────────────────
for model_cfg in "${MODEL_CONFIGS[@]}"; do
    read -r MODEL_ID ARCH BACKEND BATCH_SIZE SOURCE_NAME SOURCE_USER <<< "$model_cfg"
    SOURCE_URL="https://huggingface.co/api/models/${MODEL_ID}"
    MODEL_FOLDER="${MODEL_ID//\//-}"

    echo "████████████████████████████████████████████████████████████████████████"
    echo "  Submitting: ${MODEL_ID} (${ARCH} / ${BACKEND}) -> ${LANGUAGE_CONFIG}"
    echo "████████████████████████████████████████████████████████████████████████"

    hf jobs run \
        --flavor "$FLAVOR" \
        --timeout 8h \
        --secrets HF_TOKEN="${HF_TOKEN:-}" \
        --env HF_AUDIO_DECODER_BACKEND="soundfile" \
        ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" \
        "hf.co/spaces/${SPACE}" \
        bash -c "
            python -m wazobia_bench.run_eval \
                --config-name=${LANGUAGE_CONFIG} \
                model.model_id=${MODEL_ID} \
                model.arch=${ARCH} \
                model.backend=${BACKEND} \
                model.batch_size=${BATCH_SIZE} \
                source.url='${SOURCE_URL}' \
                source.name='${SOURCE_NAME}' \
                source.user='${SOURCE_USER}' \
                exp_manager.output_dir='/results/${MODEL_FOLDER}' \
                exp_manager.push_to_hub=false \
                exp_manager.push_to_model_repo=true
        " &
done

if [[ -n "$ORG_NAME" ]]; then
    echo "Live status: https://huggingface.co/organizations/${ORG_NAME}/settings/jobs"
else
    echo "Live status: https://huggingface.co/settings/jobs"
fi

wait
echo "All jobs submitted."
