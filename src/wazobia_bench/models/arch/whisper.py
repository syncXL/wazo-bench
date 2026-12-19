from collections.abc import Mapping

import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from wazobia_bench.schema import data
from wazobia_bench.models.backend import register_arch
from wazobia_bench.models.arch.base import BaseASRModule


@register_arch(backend="transformers", arch="whisper")
class Whisper(BaseASRModule):

    def __init__(
        self,
        model_id: str,
        sample_rate: int = 16000,
        coverage: Mapping[str, str] | None = None,
        use_adapter: bool = False,
        dtype: str | torch.dtype = "bfloat16",
        **generation_kwargs,
    ):
        super().__init__(
            model_id,
            sample_rate,
            coverage,
            use_adapter,
            dtype=dtype,
            **generation_kwargs,
        )

        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
        )


    def _resolve_decoder_prompt(
        self,
        lang: str,
        batch_size: int,
    ) -> tuple[list[tuple[int, int]] | None, torch.Tensor | None]:
        is_explicit_token = lang.startswith("<|") and lang.endswith("|>")
        if not is_explicit_token:
            try:
                forced_decoder_ids = self.processor.get_decoder_prompt_ids(task="transcribe", language=lang)
                lang_token_id = forced_decoder_ids[0][1] if forced_decoder_ids else None
                lang_to_id = getattr(self.model.generation_config, "lang_to_id", None)
                if not isinstance(lang_to_id, Mapping) or lang_token_id in lang_to_id.values():
                    return forced_decoder_ids, None
            except (ValueError, KeyError):
                pass

        tokenizer = self.processor.tokenizer
        vocab = tokenizer.get_vocab()
        token_candidates = [lang] if is_explicit_token else [f"<|{lang}|>", lang]
        lang_token_id: int | None = None
        for candidate in token_candidates:
            if candidate in vocab:
                lang_token_id = vocab[candidate]
                break

        if lang_token_id is None:
            raise ValueError(
                f"Language {lang!r} is neither a supported Whisper language nor present in tokenizer vocab."
            )

        sot_id = (
            getattr(self.model.generation_config, "decoder_start_token_id", None)
            or getattr(self.model.config, "decoder_start_token_id", None)
            or vocab.get("<|startoftranscript|>")
        )
        task_to_id = getattr(self.model.generation_config, "task_to_id", None) or {}
        transcribe_id = task_to_id.get("transcribe") or vocab.get("<|transcribe|>")
        no_ts_id = getattr(self.model.generation_config, "no_timestamps_token_id", None) or vocab.get(
            "<|notimestamps|>"
        )
        prompt = [tok_id for tok_id in (sot_id, lang_token_id, transcribe_id, no_ts_id) if tok_id is not None]
        decoder_input_ids = torch.tensor([prompt] * batch_size, dtype=torch.long, device=self.device)
        return None, decoder_input_ids

    def transcribe_batch(self, batch: data.ASRBatch) -> list[str]:
        raw_audios = [
            batch.audio_signal[i, :int(length)].detach().cpu().numpy()
            for i, length in enumerate(batch.audio_lengths)
        ]
        forced_decoder_ids = None
        decoder_input_ids = None
        if self.coverage:
            lang = self.coverage.get(batch.language)
            if lang is not None:
                forced_decoder_ids, decoder_input_ids = self._resolve_decoder_prompt(
                    lang, len(raw_audios)
                )

        inputs = self.processor(raw_audios, sampling_rate=self.sample_rate, return_tensors='pt', return_attention_mask=True)
        input_features = inputs.input_features.to(self.device, dtype=self.model.dtype)
        attention_mask = inputs.attention_mask.to(self.device)

        generate_kwargs = dict(self.generation_kwargs)
        if forced_decoder_ids is not None:
            generate_kwargs["forced_decoder_ids"] = forced_decoder_ids
        elif decoder_input_ids is not None:
            generate_kwargs["decoder_input_ids"] = decoder_input_ids

        predicted_ids = self.model.generate(
            input_features,
            attention_mask=attention_mask,
            **generate_kwargs,
        )

        return self.processor.batch_decode(predicted_ids, skip_special_tokens=True)