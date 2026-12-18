from collections.abc import Mapping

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
        **generation_kwargs,
    ):
        super().__init__(model_id, sample_rate, coverage, use_adapter, **generation_kwargs)

        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id)


    def transcribe_batch(self, batch: data.ASRBatch) -> list[str]:
        raw_audios = [
            batch.audio_signal[i, :int(length)].detach().cpu().numpy()
            for i, length in enumerate(batch.audio_lengths)
        ]
        forced_decoder_ids = None
        if self.coverage:
            lang = self.coverage.get(batch.language)
            if lang is not None:
                forced_decoder_ids = self.processor.get_decoder_prompt_ids(task="transcribe", language=lang)

        inputs = self.processor(raw_audios, sampling_rate=self.sample_rate, return_tensors='pt', return_attention_mask=True)
        input_features = inputs.input_features.to(self.device, dtype=self.model.dtype)
        attention_mask = inputs.attention_mask.to(self.device)

        predicted_ids = self.model.generate(
            input_features,
            attention_mask=attention_mask,
            forced_decoder_ids=forced_decoder_ids,
            **self.generation_kwargs
        )

        return self.processor.batch_decode(predicted_ids, skip_special_tokens=True)