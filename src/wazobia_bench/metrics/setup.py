from collections import defaultdict
from collections.abc import MutableSequence, Mapping, Sequence


import re
import unicodedata
from typing import Any

import torchmetrics
from wazobia_bench.schema.base import NormCFG
from .ter.impl import TER

METRICS_LIST = {
    "wer" : torchmetrics.WordErrorRate,
    "cer" : torchmetrics.CharErrorRate,
    "ter": TER
}


def normalize(texts, remove_digits: bool, preserve_diacritics: bool):
    normalized_texts = []
    for text in texts:
        if remove_digits:
            text = re.sub(r"\d", "", text)
        if not preserve_diacritics:
            text = "".join(
                char
                for char in unicodedata.normalize("NFD", text)
                if not unicodedata.combining(char)
            )
            text = unicodedata.normalize("NFC", text)
        normalized_texts.append(text)
    return normalized_texts


def compute_slice_metrics(
    slice_name: str,
    preds: list[str],
    refs: list[str],
    total_audio_sec: float,
    total_infer_sec: float,
    requested_metrics: MutableSequence[str],
    norm_cfg: NormCFG,
    lang_id: str | None = None,
) -> Mapping[str, float]:
    resolved_lang_id = lang_id if lang_id is not None else slice_name.rsplit("_", 1)[-1]
    metrics_obj = torchmetrics.MetricCollection(
        {
            m: METRICS_LIST[m](lang_id=resolved_lang_id) if m == "ter" else METRICS_LIST[m]()
            for m in requested_metrics
            if m != "rtfx"
        },
        prefix=slice_name + "_",
    )

    preds = normalize(preds, norm_cfg.remove_digits, norm_cfg.preserve_diacritics)
    refs = normalize(refs, norm_cfg.remove_digits, norm_cfg.preserve_diacritics)

    metrics = {k: float(v) for k, v in metrics_obj(preds, refs).items()}
    if "rtfx" in requested_metrics:
        rtfx = total_audio_sec / total_infer_sec
        metrics |= {"rtfx": rtfx}
    return metrics


def compute_aggregate(
    computed_metrics: Mapping[str, float],
    group_by: Sequence[str],
    overall: bool,
) -> Mapping[str, float]:
    groups = defaultdict(list)
    for task_id, value in computed_metrics.items():
        if task_id == "rtfx":
            continue
        slice_name, metric = task_id.rsplit("_", 1)
        corpus, lang = slice_name.rsplit("_", 1)
        if "source" in group_by:
            groups[f"{corpus}_{metric}"].append(value)
        if "language" in group_by:
            groups[f"{lang}_{metric}"].append(value)
        if overall:
            groups[f"mean_{metric}"].append(value)

    groups = {task_id: sum(value) / len(value) for task_id, value in groups.items()}
    return computed_metrics | groups


