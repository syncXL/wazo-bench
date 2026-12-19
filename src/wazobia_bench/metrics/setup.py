from collections import defaultdict
from collections.abc import Mapping, MutableSequence, Sequence
from typing import Any

import torchmetrics
from wazobia_bench.normalize import NORMALIZER_VERSION, base_normalize, normalize_pair
from wazobia_bench.schema.base import NormCFG, PostPredictionCFG
from .ter.impl import TER

try:
    import editdistance as _editdistance
except ImportError:
    _editdistance = None

METRICS_LIST = {
    "wer": torchmetrics.WordErrorRate,
    "cer": torchmetrics.CharErrorRate,
    "ter": TER,
}


def _fast_wer(preds: list[str], refs: list[str]) -> float:
    errors = 0
    total = 0
    for pred, ref in zip(preds, refs):
        ref_tokens = ref.split()
        errors += _editdistance.eval(pred.split(), ref_tokens)
        total += len(ref_tokens)
    return float(errors / total) if total > 0 else 0.0


def _fast_cer(preds: list[str], refs: list[str]) -> float:
    errors = 0
    total = 0
    for pred, ref in zip(preds, refs):
        errors += _editdistance.eval(pred, ref)
        total += len(ref)
    return float(errors / total) if total > 0 else 0.0


def normalize(texts, remove_digits: bool, preserve_diacritics: bool):
    return base_normalize(texts, remove_digits=remove_digits, preserve_diacritics=preserve_diacritics)


def compute_slice_metrics(
    slice_name: str,
    preds: list[str],
    refs: list[str],
    total_audio_sec: float,
    total_infer_sec: float,
    requested_metrics: MutableSequence[str],
    norm_cfg: NormCFG,
    lang_id: str | None = None,
    post_cfg: PostPredictionCFG | Mapping[str, Any] | None = None,
) -> Mapping[str, float]:
    resolved_lang_id = lang_id if lang_id is not None else slice_name.rsplit("_", 1)[-1]
    preds, refs = normalize_pair(
        preds,
        refs,
        lang_id=resolved_lang_id,
        norm_cfg=norm_cfg,
        post_cfg=post_cfg,
    )

    metrics: dict[str, float] = {}
    tm_requested: list[str] = []
    for m in requested_metrics:
        if m == "rtfx":
            continue
        if _editdistance is not None and m == "wer":
            metrics[f"{slice_name}_wer"] = _fast_wer(preds, refs)
        elif _editdistance is not None and m == "cer":
            metrics[f"{slice_name}_cer"] = _fast_cer(preds, refs)
        else:
            tm_requested.append(m)

    if tm_requested:
        metrics_obj = torchmetrics.MetricCollection(
            {
                m: METRICS_LIST[m](lang_id=resolved_lang_id) if m == "ter" else METRICS_LIST[m]()
                for m in tm_requested
            },
            prefix=slice_name + "_",
        )
        metrics.update({k: float(v) for k, v in metrics_obj(preds, refs).items()})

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


