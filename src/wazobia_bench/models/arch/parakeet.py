from collections.abc import Mapping
from omegaconf import open_dict

from wazobia_bench.schema.data import ASRBatch
from wazobia_bench.models.backend import register_arch
from wazobia_bench.models.arch.base import BaseASRModule


@register_arch(backend="nemo", arch="parakeet")
class Parakeet(BaseASRModule):
    def __init__(
        self,
        model_id: str,
        sample_rate: int = 16000,
        coverage: Mapping[str, str] | None = None,
        use_adapter: bool = False,
        **generation_kwargs,
    ):
        super().__init__(model_id, sample_rate, coverage, use_adapter, **generation_kwargs)
        import nemo.collections.asr as nemo_asr

        cfg = nemo_asr.models.ASRModel.from_pretrained(model_id, return_config=True)
        with open_dict(cfg):
            if "loss" in cfg and "loss_name" in cfg.loss:
                cfg.loss.loss_name = "default"
        
        self.model = nemo_asr.models.ASRModel.from_pretrained(
            model_id,
            override_config_path=cfg,
        )
        
        self.model.eval()

    def transcribe_batch(self, batch: ASRBatch) -> list[str]:
        logits = self.model.forward(input_signal=batch.audio_signal, input_signal_length=batch.audio_lengths)
        transcripts = self.model.decoding.ctc_decoder_predictions_tensor(logits)
        
        return [t.text if hasattr(t,"text") else str(t) for t in transcripts]