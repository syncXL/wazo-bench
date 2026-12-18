"""Needleman-Wunsch alignment over tone-bearing units."""

from collections.abc import Sequence
from dataclasses import dataclass

from .tones import ToneUnit, masked_tone_distance


@dataclass(frozen=True, slots=True)
class AlignmentStep:
    reference: ToneUnit | None
    hypothesis: ToneUnit | None
    cost: float


def needleman_wunsch(
    reference: Sequence[ToneUnit],
    hypothesis: Sequence[ToneUnit],
    *,
    gap_cost: float = 1.0,
) -> tuple[AlignmentStep, ...]:
    """Globally align two tone-unit sequences with minimum total cost.

    Diagonal steps use Equation 1's tone-only distance. Gap cost is exposed as a
    benchmark protocol choice because the paper states Needleman-Wunsch usage but
    does not specify its gap penalty.
    """
    if gap_cost < 0:
        raise ValueError("gap_cost cannot be negative")

    rows, columns = len(reference) + 1, len(hypothesis) + 1
    score = [[0.0] * columns for _ in range(rows)]
    move = [[""] * columns for _ in range(rows)]
    for row in range(1, rows):
        score[row][0], move[row][0] = row * gap_cost, "delete"
    for column in range(1, columns):
        score[0][column], move[0][column] = column * gap_cost, "insert"

    for row in range(1, rows):
        for column in range(1, columns):
            diagonal = score[row - 1][column - 1] + masked_tone_distance(
                reference[row - 1], hypothesis[column - 1]
            )
            delete = score[row - 1][column] + gap_cost
            insert = score[row][column - 1] + gap_cost
            score[row][column], move[row][column] = min(
                (diagonal, "match"), (delete, "delete"), (insert, "insert"), key=lambda item: item[0]
            )

    alignment: list[AlignmentStep] = []
    row, column = len(reference), len(hypothesis)
    while row or column:
        current_move = move[row][column]
        if current_move == "match":
            ref_unit, hyp_unit = reference[row - 1], hypothesis[column - 1]
            alignment.append(AlignmentStep(ref_unit, hyp_unit, masked_tone_distance(ref_unit, hyp_unit)))
            row, column = row - 1, column - 1
        elif current_move == "delete":
            alignment.append(AlignmentStep(reference[row - 1], None, gap_cost))
            row -= 1
        elif current_move == "insert":
            alignment.append(AlignmentStep(None, hypothesis[column - 1], gap_cost))
            column -= 1
        else:
            raise RuntimeError("alignment backtrace reached an invalid state")
    return tuple(reversed(alignment))
