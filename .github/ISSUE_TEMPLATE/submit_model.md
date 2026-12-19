---
name: Submit a Model for Evaluation
about: Request evaluation of an ASR model on Wazo-Bench
title: "[Model Submission] <org/model-name>"
labels: model-submission
assignees: ''
---

### Model Details

- **`model_id`** (Hugging Face model ID): 
- **`arch`** (`whisper` | `wav2vec2` | `seamless` | `parakeet` | `omniasrllm`): 
- **`backend`** (`transformers` | `nemo`): 
- **`coverage`** (ISO 639-3 -> model language/adapter code mapping, or `null` for multilingual default):
  ```yaml
  # Example:
  # yor: yoruba
  # hau: hausa
  # ibo: <|ig|>
  # pcm: <|pcm|>
  ```
- **`license`**: 

### Optional Configuration

- **Adapter required (`use_adapter`)**: `false`
- **Preferred `dtype`**: `bfloat16`
- **Prediction post-processing (`strip_text` / `strip_regex`)**: None
- **Notes / Model Card Link**: 
