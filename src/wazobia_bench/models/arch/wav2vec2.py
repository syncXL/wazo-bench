import torch

from collections.abc import Mapping

from transformers import AutoProcessor, Wav2Vec2ForCTC
from wazobia_bench.schema.data import ASRBatch
from wazobia_bench.models.backend import register_arch
from wazobia_bench.models.arch.base import BaseASRModule


@register_arch(backend="transformers", arch="wav2vec2")
class Wav2Vec2(BaseASRModule):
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
        self.model = Wav2Vec2ForCTC.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
        )
        self._current_adapter = None

    def transcribe_batch(self, batch: ASRBatch) -> list[str]:
        lang_id = self.coverage.get(batch.language, batch.language) if self.coverage else batch.language
        if self.use_adapter and self._current_adapter != lang_id:
            with torch.inference_mode(False), torch.no_grad():
                self.processor.tokenizer.set_target_lang(lang_id)
                self.model.load_adapter(lang_id)
            self._current_adapter = lang_id

        raw_audios = [
            batch.audio_signal[i, : int(length)].detach().cpu().numpy()
            for i, length in enumerate(batch.audio_lengths)
        ]
        inputs = self.processor(
            raw_audios,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding=True,
        )
        inputs = {
            k: v.to(self.device, dtype=self.model.dtype) if torch.is_floating_point(v) else v.to(self.device)
            for k, v in inputs.items()
        }
        outputs = self.model(**inputs).logits

        ids = torch.argmax(outputs, dim=-1)
        transcriptions = self.processor.batch_decode(ids)
        return transcriptions