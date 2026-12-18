"""Turn orthographic tone marks into tone-bearing feature vectors.

Provides per-language tone-bearer and tone-extraction policies keyed by
``lang_id`` (currently ``yor`` and ``ibo``). It is not a complete G2P system.
"""

from dataclasses import dataclass
import sys
import unicodedata

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from enum import Enum

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)


ACUTE = "\u0301"
GRAVE = "\u0300"
MACRON = "\u0304"
DEFAULT_TONE_BEARERS = frozenset("aeiouẹọ")


class Tone(StrEnum):
    HIGH = "high"
    LOW = "low"
    MID = "mid"


@dataclass(frozen=True, slots=True)
class TonePolicy:
    """Per-language orthographic tone-bearing and unmarked-tone rules."""

    tone_bearers: frozenset[str]
    unmarked_tone: Tone = Tone.MID


LANGUAGE_TONE_POLICIES: dict[str, TonePolicy] = {
    "yor": TonePolicy(
        tone_bearers=frozenset("aeiouẹọ"),
        unmarked_tone=Tone.MID,
    ),
    # TODO: Verify Igbo downstep (macron) vs. unmarked tone convention against
    # the language specification doc; currently scoped to acute/grave/macron
    # extraction so igbosync_ibo can be scored without affecting Yoruba rules.
    "ibo": TonePolicy(
        tone_bearers=frozenset("aeiouịọụ"),
        unmarked_tone=Tone.MID,
    ),
}


def get_tone_policy(lang_id: str) -> TonePolicy:
    """Return the configured ``TonePolicy`` for ``lang_id``."""
    try:
        return LANGUAGE_TONE_POLICIES[lang_id]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported TER language {lang_id!r}; supported: {sorted(LANGUAGE_TONE_POLICIES)}"
        ) from exc


@dataclass(frozen=True, slots=True)
class ToneUnit:
    """A tone-bearing grapheme and its lexical tone."""

    grapheme: str
    tone: Tone


def extract_tone_units(
    text: str,
    *,
    lang_id: str | None = None,
    tone_bearers: frozenset[str] | None = None,
    unmarked_tone: Tone | None = None,
) -> tuple[ToneUnit, ...]:
    """Extract tone-bearing units after Unicode NFD decomposition.

    Acute maps to high, grave to low, macron to mid, and an unmarked tone bearer
    maps to ``unmarked_tone`` (resolved from ``lang_id`` policy when provided).
    Dot-below and dot-above remain part of the display grapheme but are not tone
    features.
    """
    policy = get_tone_policy(lang_id) if lang_id is not None else None
    resolved_bearers = (
        tone_bearers
        if tone_bearers is not None
        else (policy.tone_bearers if policy is not None else DEFAULT_TONE_BEARERS)
    )
    resolved_unmarked = (
        unmarked_tone
        if unmarked_tone is not None
        else (policy.unmarked_tone if policy is not None else Tone.MID)
    )

    units: list[ToneUnit] = []
    base: str | None = None
    marks: list[str] = []

    def flush() -> None:
        if base is None or base.casefold() not in resolved_bearers:
            return
        units.append(ToneUnit(base + "".join(marks), _tone_from_marks(marks, resolved_unmarked)))

    for character in unicodedata.normalize("NFD", text):
        if unicodedata.combining(character):
            if base is not None:
                marks.append(character)
            continue
        flush()
        base, marks = character, []
    flush()
    return tuple(units)


def tone_feature_vector(tone: Tone) -> tuple[int, int, int]:
    """Return HIGH, LOW, MID values using the paper's +/- feature convention."""
    return {
        Tone.HIGH: (1, -1, -1),
        Tone.LOW: (-1, 1, -1),
        Tone.MID: (-1, -1, 1),
    }[tone]


def masked_tone_distance(reference: ToneUnit, hypothesis: ToneUnit) -> float:
    """Apply Equation 1 restricted to the three tone-related dimensions."""
    reference_vector = tone_feature_vector(reference.tone)
    hypothesis_vector = tone_feature_vector(hypothesis.tone)
    mask = [int(ref != 0 or hyp != 0) for ref, hyp in zip(reference_vector, hypothesis_vector)]
    numerator = sum(
        int(ref != hyp) * active
        for ref, hyp, active in zip(reference_vector, hypothesis_vector, mask)
    )
    return numerator / sum(mask)


def _tone_from_marks(marks: list[str], unmarked_tone: Tone) -> Tone:
    tone_marks = [mark for mark in marks if mark in {ACUTE, GRAVE, MACRON}]
    if not tone_marks:
        return unmarked_tone
    last_mark = tone_marks[-1]
    if last_mark == ACUTE:
        return Tone.HIGH
    if last_mark == GRAVE:
        return Tone.LOW
    return Tone.MID
