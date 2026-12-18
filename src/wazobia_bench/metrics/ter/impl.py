"""Corpus-level TER calculation built on inspectable alignments."""
import torch

from collections.abc import Sequence
from dataclasses import dataclass

from torchmetrics import Metric

from .alignment import AlignmentStep, needleman_wunsch
from .tones import Tone, extract_tone_units


@dataclass(frozen=True, slots=True)
class TERResult:
    ter: float
    total_cost: float
    reference_units: int
    alignments: tuple[tuple[AlignmentStep, ...], ...]


class TER(Metric):
    def __init__(
        self,
        gap_cost: float = 1.0,
        unmarked_tone: Tone | None = None,
        lang_id: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.lang_id = lang_id
        self.unmarked_tone = unmarked_tone
        self.g = gap_cost
        self.add_state("total_cost", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("reference_tones", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: Sequence[str], target: Sequence[str]) -> None:
        if len(preds) != len(target):
            raise ValueError("predictions and references must have the same number of utterances")

        all_alignments: list[tuple[AlignmentStep, ...]] = []
        for prediction, reference in zip(preds, target):
            reference_tones = extract_tone_units(
                reference, lang_id=self.lang_id, unmarked_tone=self.unmarked_tone
            )
            prediction_tones = extract_tone_units(
                prediction, lang_id=self.lang_id, unmarked_tone=self.unmarked_tone
            )
            if not reference_tones:
                continue

            alignment = needleman_wunsch(reference_tones, prediction_tones, gap_cost=self.g)
            all_alignments.append(alignment)
            self.total_cost += sum(step.cost for step in alignment)
            self.reference_tones += len(reference_tones)

    def compute(self) -> float:
        return self.total_cost / (self.reference_tones + 1e-9)