# Wazobia-Bench (`wazo-bench`)

Evaluation harness, Modal GPU runner, and offline metric recomputation toolkit for **Wazo-Bench** — the pan-African Automatic Speech Recognition (ASR) benchmark across 24 African languages and multiple regional suites.

---

## Overview & Links

- **Leaderboard Space:** [nolimitsxl/Wazo-Bench](https://huggingface.co/spaces/nolimitsxl/Wazo-Bench)
- **Benchmark Dataset:** [nolimitsxl/wazobia-asr-leaderboard](https://huggingface.co/datasets/nolimitsxl/wazobia-asr-leaderboard)
- **Results Storage Bucket:** [`nolimitsxl/wazobia-asr-bench-results`](https://huggingface.co/buckets/nolimitsxl/wazobia-asr-bench-results)
- **Data Curation Pipeline:** [syncXL/wazobia](https://github.com/syncXL/wazobia)
- **Evaluation & Modal Runner (`wazo-bench`):** [syncXL/wazo-bench](https://github.com/syncXL/wazo-bench)

---

## Supported Architectures

Registered in [`ARCH_REGISTRY`](src/wazobia_bench/models/arch/__init__.py) and configured via `model.arch` / `model.backend`:

| `model.arch` | `model.backend` | Wrapper | Example Models |
| --- | --- | --- | --- |
| `whisper` | `transformers` | `Whisper` | `openai/whisper-large-v3`, `AIHubSN/M-Kiriku-ASR`, `Axiveri/NaijaVox-2.0` |
| `wav2vec2` | `transformers` | `Wav2Vec2` | `facebook/mms-1b-all` (with `model.use_adapter=true`) |
| `seamless` | `transformers` | `Seamless` | `UBC-NLP/Simba-S` |
| `parakeet` | `nemo` | `Parakeet` | `nvidia/parakeet-tdt-0.6b-v3`, `ogunlao/SBPN_multilingual_large` |
| `omniasrllm` | `transformers` | `OmniASRLLM` | `hf-audio/omniasr-llm-7b-v2` |

`Whisper` automatically falls back to building `decoder_input_ids` from the tokenizer vocabulary when a mapped language code (e.g. `<|ig|>`, `<|pcm|>`, `<|wo|>`, `<|pu|>`, `<|se|>`) is not in Whisper's default language registry.

---

## Quickstart & CLI Usage

### 1. Local Development Setup (`uv`)

```bash
git clone https://github.com/syncXL/wazo-bench.git
cd wazo-bench

# Core transformers + Lightning dependencies
uv sync

# Include NeMo ASR optional dependencies (for Parakeet / .nemo models)
uv sync --extra nemo
```

Run a quick single-language evaluation locally:

```bash
uv run python -m wazobia_bench.run_eval \
  --config-name=languages/yoruba \
  model.model_id=openai/whisper-small \
  model.arch=whisper \
  model.backend=transformers \
  source.url=https://huggingface.co/api/models/openai/whisper-small \
  source.name=whisper-small \
  source.user=openai
```

### 2. Running Benchmarks on Modal (`L40S`)

[modal_app.py](modal_app.py) provisions a fixed `L40S` GPU container (`timeout=43200` seconds / 12 hours) with a persistent Hugging Face cache volume (`hf-cache`) so RTFx and Pareto frontier comparisons remain hardware-consistent.

Run the Nigeria preset (`regions/nigeria`):

```bash
modal run modal_app.py \
  --config-name regions/nigeria \
  --overrides 'model.model_id=Axiveri/NaijaVox-2.0 model.arch=whisper model.backend=transformers model.coverage="{yor: yoruba, hau: hausa, ibo: <|ig|>, pcm: <|pcm|>}" model.skip_uncovered=true exp_manager.push_to_hub=true source.url=https://huggingface.co/api/models/Axiveri/NaijaVox-2.0 source.name=NaijaVox-2.0 source.user=Axiveri'
```

Run the full pan-African suite (`global`) with resumable slice skipping (`exp_manager.skip_if_exists=true`):

```bash
modal run modal_app.py \
  --config-name global \
  --overrides 'model.model_id=UBC-NLP/Simba-S model.arch=seamless model.backend=transformers model.skip_uncovered=true exp_manager.skip_if_exists=true exp_manager.push_to_hub=true model.coverage="{amh: amh, ful: fuv, ibo: ibo, lug: lug, luo: luo, nya: nya, orm: gaz, sna: sna, som: som, swa: swh, yor: yor, zul: zul}" source.url=https://huggingface.co/api/models/UBC-NLP/Simba-S source.name=Simba-S source.user=UBC-NLP'
```

### 3. Offline Metric Recomputation (No GPU Required)

Raw per-utterance predictions (`result/<slice_name>.jsonl`) are preserved separately from derived summary metrics so normalization rules or post-processing regexes can be iterated offline:

```bash
# Recompute only Nigerian Pidgin (pcm) slices and push updated summaries
uv run python -m wazobia_bench.recompute_metrics \
  --model-id facebook/mms-1b-all \
  --lang pcm \
  --push

# Recompute all slices with model-specific prediction tag stripping
uv run python -m wazobia_bench.recompute_metrics \
  --model-id ogunlao/SBPN_multilingual_large \
  'model.post_prediction.strip_regex=["<\\|.*?\\|>","<.*?>"]' \
  --push
```

Before overwriting `.eval_results/wazobia-asr-leaderboard.yaml` or `metadata.json`, `recompute_metrics` writes `.bak` backups locally (and excludes `*.bak` during bucket sync).

---

## Methodology

### Three-Stage Normalization Pipeline (`normalizer_version: "v2"`)

Every `(prediction, reference)` pair passes sequentially through three composable stages in [`normalize_pair`](src/wazobia_bench/normalize/__init__.py):

1. **Stage 1 — `model_postprocess` (Predictions ONLY):** Applies `model.post_prediction.strip_text` and `model.post_prediction.strip_regex` strictly to model predictions, never to ground-truth references.
2. **Stage 2 — `language_normalize` (Predictions & References):** Runs deterministic language-specific normalization on both predictions and references (e.g., vendored Nigerian Pidgin `pcm` homophone normalization in [pcm.py](src/wazobia_bench/normalize/pcm.py)).
3. **Stage 3 — `base_normalize` (Predictions & References):** Unicode NFC normalization, lowercasing, optional digit removal, punctuation/symbol stripping, and whitespace collapsing while preserving diacritics by default (`preserve_diacritics: true`).

Each run stamps its `normalizer_version` into `metadata.json`.

### Metrics

- **WER / CER:** Word Error Rate and Character Error Rate computed across every slice, aggregated by language, corpus source, and global mean.
- **TER (Tone Error Rate):** Needleman-Wunsch alignment over lexical tone-bearing vowels (`has_tones: true` slices in `yor` and `ibo`) to measure diacritic/tone accuracy on tonal languages.
- **RTFx (Raw Inverse Real-Time Factor):** Computed per run as:
  $$\text{RTFx} = \frac{\text{total\_audio\_sec}}{\text{total\_infer\_sec}}$$
  timed strictly around `transcribe_batch(...)` on fixed `L40S` hardware with `sync_device(...)` barriers.

### Leaderboard Ranking & Pareto Frontier

- **Coverage & David AI `Avg. Rank`:** Because African ASR models vary widely in language support, rankings report both declared/evaluated **Coverage** and **Avg. Rank** (mean per-task rank across a model's covered slices) rather than penalizing specialized regional models on unsupported languages.
- **Open ASR-Style Pareto Plots:** Each run logs `rtfx`, `num_params`, `checkpoint_size_mb`, `requested_batch_size`, `effective_batch_size` (with adaptive CUDA OOM halving), and `gpu_name` in `metadata.json` for accuracy-vs-throughput and accuracy-vs-footprint Pareto visualizations.

---

## Dataset Notes

- **AfriSpeech / JW Yorùbá Alignment Artifact:** In AfriSpeech and JW-derived Yorùbá segments, audio recordings sometimes include spoken paragraph headers or inline image descriptions that are omitted from the published reference transcripts. Consequently, absolute WER ceilings on affected Yorùbá slices reflect insertion differences from those unaligned spoken segments alongside true recognition errors.

---

## Key Engineering Findings

- **Language Tag Stripping Impact (`SBPN_multilingual_large`):** Stripping residual `<|ha|>`, `<|ig|>`, `<|pd|>`, and `<|yo|>` tokens from predictions via Stage 1 post-processing (alongside Stage 2 Pidgin normalization) reduced `SBPN_multilingual_large` `mean_wer` from `0.4291` to `0.3424` (`-8.67` pts) and `mean_cer` from `0.2791` to `0.1849` (`-9.43` pts), and lowered `africanvoices_pcm` WER on `facebook/mms-1b-all` from `0.4542` to `0.3849` (`-6.93` pts) via `pcm` homophone normalization.
- **CTC vs. RNNT Raw `RTFx`:** On `L40S`, non-autoregressive CTC (`facebook/mms-1b-all`, raw `RTFx ≈ 477.8`) substantially outperforms step-by-step RNNT/TDT decoding without CUDA graphs (`ogunlao/SBPN_multilingual_large` / Parakeet-TDT, raw `RTFx ≈ 95.9`) in raw inference throughput.

---

## Submitting a Model

Want your ASR model evaluated on Wazo-Bench? Open a GitHub issue using the **Submit a Model** template ([`.github/ISSUE_TEMPLATE/submit_model.md`](.github/ISSUE_TEMPLATE/submit_model.md)) with your `model_id`, `arch`, `backend`, `coverage`, and `license`.

---

## Citation

If you use Wazo-Bench or `wazo-bench` in your work, please cite [CITATION.bib](CITATION.bib).
