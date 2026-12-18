from dataclasses import dataclass
from torch import Tensor


@dataclass
class ASRBatch:
    audio_signal: Tensor
    audio_lengths: Tensor
    references: list[str]
    language: str #not a list since it's per slice