from collections.abc import Mapping
import torch
from omegaconf import open_dict

from wazobia_bench.schema.data import ASRBatch
from wazobia_bench.models.backend import register_arch
from wazobia_bench.models.arch.base import BaseASRModule
from omegaconf import open_dict


@register_arch(backend="nemo", arch="parakeet")
class Parakeet(BaseASRModule):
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
        import nemo.collections.asr as nemo_asr

        cfg = nemo_asr.models.ASRModel.from_pretrained(model_id, return_config=True)
        with open_dict(cfg):
            if "loss" in cfg and "loss_name" in cfg.loss:
                cfg.loss.loss_name = "default"
        
        self.model = nemo_asr.models.ASRModel.from_pretrained(
            model_id,
            override_config_path=cfg,
        )

        if hasattr(self.model, "change_decoding_strategy") and hasattr(self.model.cfg, "decoding"):
            decoding_cfg = self.model.cfg.decoding
            with open_dict(decoding_cfg):
                if "greedy" in decoding_cfg:
                    decoding_cfg.greedy.use_cuda_graph_decoder = False
                    decoding_cfg.greedy.loop_labels = False
            self.model.change_decoding_strategy(decoding_cfg)

        
        self.model.eval()

    def transcribe_batch(self, batch: ASRBatch) -> list[str]:
        input_signal = batch.audio_signal
        input_signal_length = batch.audio_lengths
        if hasattr(self.model.decoding, "rnnt_decoder_predictions_tensor"):
            # RNNT / TDT models (like SBPN_multilingual_large)
            encoded, encoded_len = self.model.forward(
                input_signal=input_signal,
                input_signal_length=input_signal_length,
            )
            hypotheses = self.model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=encoded,
                encoded_lengths=encoded_len,
            )
            transcripts = [
                h.text if hasattr(h, "text") else str(h) for h in hypotheses
            ]
        elif hasattr(self.model.decoding, "ctc_decoder_predictions_tensor"):
            # CTC models
            logits = self.model.forward(
                input_signal=input_signal,
                input_signal_length=input_signal_length,
            )
            transcripts = self.model.decoding.ctc_decoder_predictions_tensor(logits)

        
        return transcripts