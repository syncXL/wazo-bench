import time
from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch
from lightning import LightningModule
from wazobia_bench.schema.data import ASRBatch
from wazobia_bench import utils


class BaseASRModule(LightningModule, ABC):
    def __init__(
        self,
        model_id: str,
        sample_rate: int = 16_000,
        coverage: Mapping[str, str] | None = None,
        use_adapter: bool = False,
        dtype: str | torch.dtype = "bfloat16",
        **generation_kwargs,
    ):
        super().__init__()
        self.model_id = model_id
        self.sample_rate = sample_rate
        self.coverage = coverage
        self.use_adapter = use_adapter
        self.torch_dtype = self._resolve_dtype(dtype)
        self.generation_kwargs = generation_kwargs

    @staticmethod
    def _resolve_dtype(dtype: str | torch.dtype | None) -> torch.dtype:
        if isinstance(dtype, torch.dtype):
            return dtype
        if dtype is None or dtype == "auto":
            return torch.bfloat16
        resolved = getattr(torch, dtype, None)
        if not isinstance(resolved, torch.dtype):
            raise ValueError(f"Unsupported torch dtype: {dtype!r}")
        return resolved

    @abstractmethod
    def transcribe_batch(self, batch: ASRBatch) -> list[str]:
        ...

    def predict_step(self, batch: ASRBatch, batch_idx: int) -> dict:
        utils.sync_device(self.device)
        t0 = time.perf_counter()
        predictions = self.transcribe_batch(batch)

        utils.sync_device(self.device)
        elapsed = time.perf_counter() - t0
        return {
            "predictions": predictions,
            "references": batch.references,       # include raw text in ASRBatch!
            "audio_lengths": batch.audio_lengths.cpu().tolist(),
            "inference_time": elapsed,
            "language": batch.language,
        }
