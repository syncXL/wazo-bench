from collections.abc import Mapping

import torch
from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText

from wazobia_bench.models.arch.base import BaseASRModule
from wazobia_bench.models.backend import register_arch
from wazobia_bench.schema import data


@register_arch(backend="transformers", arch="seamless")
class Seamless(BaseASRModule):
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
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
        )
        self.model.eval()

    def transcribe_batch(self, batch: data.ASRBatch) -> list[str]:
        raw_audios = [
            batch.audio_signal[i, : int(length)].detach().cpu().numpy()
            for i, length in enumerate(batch.audio_lengths)
        ]
        tgt_lang = (
            self.coverage.get(batch.language, batch.language)
            if self.coverage
            else batch.language
        )

        inputs = self.processor(
            audio=raw_audios,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )
        model_inputs = {
            k: (
                v.to(self.device, dtype=self.model.dtype)
                if torch.is_floating_point(v)
                else v.to(self.device)
            )
            for k, v in inputs.items()
        }
        output_tokens = self.model.generate(
            **model_inputs,
            tgt_lang=tgt_lang,
            **self.generation_kwargs,
        )
        return [
            text.strip()
            for text in self.processor.batch_decode(output_tokens, skip_special_tokens=True)
        ]
