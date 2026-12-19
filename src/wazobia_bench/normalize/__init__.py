"""Staged text normalization pipeline: per-model -> per-language -> base."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any
import unicodedata

from wazobia_bench.normalize.pcm import normalize_pcm
from wazobia_bench.schema.base import NormCFG, PostPredictionCFG

NORMALIZER_VERSION = "v2"
_WHITESPACE_RE = re.compile(r"\s+")


def _read_post_field(post_cfg: PostPredictionCFG | Mapping[str, Any], key: str) -> Sequence[str]:
    if isinstance(post_cfg, Mapping):
        val = post_cfg.get(key, ())
    else:
        val = getattr(post_cfg, key, ())
    return val or ()


def model_postprocess(
    preds: Sequence[str],
    post_cfg: PostPredictionCFG | Mapping[str, Any] | None = None,
) -> list[str]:
    """Stage 1: apply model-specific text/regex stripping to predictions only."""
    if post_cfg is None:
        return [str(text) for text in preds]

    strip_text = [str(s) for s in _read_post_field(post_cfg, "strip_text") if s]
    strip_regex = [re.compile(str(pat)) for pat in _read_post_field(post_cfg, "strip_regex") if pat]

    processed: list[str] = []
    for pred in preds:
        text = "" if pred is None else str(pred)
        for literal in strip_text:
            text = text.replace(literal, "")
        for pattern in strip_regex:
            text = pattern.sub("", text)
        processed.append(text)
    return processed


def language_normalize(
    texts: Sequence[str],
    lang_id: str | None = None,
    norm_cfg: NormCFG | Mapping[str, Any] | None = None,
) -> list[str]:
    """Stage 2: apply language-specific normalization to both predictions and references."""
    remove_digits = (
        norm_cfg.get("remove_digits", True)
        if isinstance(norm_cfg, Mapping)
        else getattr(norm_cfg, "remove_digits", True)
    ) if norm_cfg is not None else True

    if lang_id == "pcm":
        return [normalize_pcm("" if t is None else str(t), remove_digits=bool(remove_digits)) for t in texts]
    return ["" if t is None else str(t) for t in texts]


def base_normalize(
    texts: Sequence[str],
    remove_digits: bool = True,
    preserve_diacritics: bool = True,
) -> list[str]:
    """Stage 3: standard lowercasing, digit/diacritic handling, punctuation stripping, and whitespace collapse."""
    normalized: list[str] = []
    for raw in texts:
        text = unicodedata.normalize("NFC", "" if raw is None else str(raw)).lower()
        if remove_digits:
            text = re.sub(r"\d+", " ", text)
        if not preserve_diacritics:
            text = "".join(
                ch for ch in unicodedata.normalize("NFD", text) if not unicodedata.combining(ch)
            )
            text = unicodedata.normalize("NFC", text)
        text = "".join(
            " " if unicodedata.category(ch).startswith(("P", "S")) else ch
            for ch in text
        )
        normalized.append(_WHITESPACE_RE.sub(" ", text).strip())
    return normalized


def normalize_pair(
    preds: Sequence[str],
    refs: Sequence[str],
    *,
    lang_id: str | None = None,
    norm_cfg: NormCFG | Mapping[str, Any] | None = None,
    post_cfg: PostPredictionCFG | Mapping[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Run Stage 1 (preds only) -> Stage 2 (both) -> Stage 3 (both)."""
    remove_digits = bool(
        norm_cfg.get("remove_digits", True)
        if isinstance(norm_cfg, Mapping)
        else getattr(norm_cfg, "remove_digits", True)
    ) if norm_cfg is not None else True
    preserve_diacritics = bool(
        norm_cfg.get("preserve_diacritics", True)
        if isinstance(norm_cfg, Mapping)
        else getattr(norm_cfg, "preserve_diacritics", True)
    ) if norm_cfg is not None else True

    # Stage 1: prediction ONLY
    preds_s1 = model_postprocess(preds, post_cfg)
    refs_s1 = ["" if r is None else str(r) for r in refs]

    # Stage 2: language-specific on BOTH
    preds_s2 = language_normalize(preds_s1, lang_id=lang_id, norm_cfg=norm_cfg)
    refs_s2 = language_normalize(refs_s1, lang_id=lang_id, norm_cfg=norm_cfg)

    # Stage 3: base normalization on BOTH
    preds_s3 = base_normalize(preds_s2, remove_digits=remove_digits, preserve_diacritics=preserve_diacritics)
    refs_s3 = base_normalize(refs_s2, remove_digits=remove_digits, preserve_diacritics=preserve_diacritics)
    return preds_s3, refs_s3


__all__ = [
    "NORMALIZER_VERSION",
    "base_normalize",
    "language_normalize",
    "model_postprocess",
    "normalize_pair",
]
