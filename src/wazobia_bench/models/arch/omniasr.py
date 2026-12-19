from collections.abc import Mapping

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

from wazobia_bench.models.arch.base import BaseASRModule
from wazobia_bench.models.backend import register_arch
from wazobia_bench.schema.data import ASRBatch


@register_arch(backend="transformers", arch="omniasrllm")
class OmniASRLLM(BaseASRModule):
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
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
        )
        self.model.eval()

    def _resolve_language(self, lang_id: str) -> str:
        if self.coverage and lang_id in self.coverage:
            mapped = self.coverage[lang_id]
            return mapped if mapped is not None else "auto"

        code = lang_id.lower()
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None:
            return code

        vocab = tokenizer.get_vocab()
        if f"<|lang:{code}|>" in vocab:
            return code
        if f"<|lang:{code}_latn|>" in vocab:
            return f"{code}_latn"

        prefix = f"<|lang:{code}_"
        for token in sorted(vocab):
            if token.startswith(prefix) and token.endswith("|>"):
                return token[len("<|lang:") : -len("|>")]

        return "auto"

    def transcribe_batch(self, batch: ASRBatch) -> list[str]:
        raw_audios = [
            batch.audio_signal[i, : int(length)].detach().cpu().numpy()
            for i, length in enumerate(batch.audio_lengths)
        ]
        lang = self._resolve_language(batch.language)

        inputs = self.processor.apply_transcription_request(
            audio=raw_audios,
            language=lang,
        ).to(self.device, dtype=self.torch_dtype)

        output_ids = self.model.generate(
            **inputs,
            **self.generation_kwargs,
        )

        generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        return [
            text.strip()
            for text in self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        ]
