import gc
from collections.abc import Mapping, Sequence
from copy import copy
from pathlib import Path
from typing import Any

import hydra
import torch

from wazobia_bench.models.setup import setup_model
from wazobia_bench.data.dm import ASRSliceDataModule, setup_datamodule
from wazobia_bench.exp_manager import setup_exp
from wazobia_bench.hf import (
    download_from_bucket,
    get_checkpoint_size_mb,
    list_bucket_result_files,
    upload_run,
    upload_to_bucket,
)
from wazobia_bench.metrics.setup import compute_slice_metrics, compute_aggregate
from wazobia_bench.normalize import NORMALIZER_VERSION
from wazobia_bench.recompute_metrics import _load_slice_records
from wazobia_bench.evaluator.setup import setup_evaluator
from wazobia_bench.schema import base


_OOM_EXCEPTIONS = tuple(
    exc for exc in (getattr(torch, "OutOfMemoryError", None), RuntimeError) if exc is not None
)


def _is_oom_error(exc: BaseException) -> bool:
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _predict_with_backoff(
    eval_module,
    model,
    slice_name: str,
    slice_dm: ASRSliceDataModule,
    slice_cfg: Mapping[str, Any],
    ds_cfg: base.DatasetCFG,
    initial_bs: int,
    adaptive_batch_size: bool,
) -> tuple[Sequence[Any], int]:
    current_bs = initial_bs
    active_dm = slice_dm
    while True:
        try:
            return eval_module.predict(model, dm=active_dm), current_bs
        except _OOM_EXCEPTIONS as exc:
            if not _is_oom_error(exc) or not adaptive_batch_size or current_bs <= 1:
                raise
            next_bs = max(1, current_bs // 2)
            print(
                f"[WARN] CUDA OOM on {slice_name} at batch_size={current_bs}; "
                f"retrying with batch_size={next_bs}"
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            current_bs = next_bs
            active_dm = ASRSliceDataModule(slice_cfg, ds_cfg, current_bs)


def _resolve_existing_slice_path(
    slice_name: str,
    result_dir: Path,
    bucket_id: str | None = None,
    model_id_slug: str | None = None,
    remote_files: set[str] | None = None,
) -> Path | None:
    """Return local raw slice file if present locally or cached in the HF bucket."""
    for ext in (".jsonl", ".json"):
        local_pth = result_dir / f"{slice_name}{ext}"
        if local_pth.is_file() and local_pth.stat().st_size > 0:
            return local_pth

    if bucket_id and model_id_slug and remote_files:
        for ext in (".jsonl", ".json"):
            fname = f"{slice_name}{ext}"
            if fname in remote_files:
                download_from_bucket(
                    bucket_id,
                    f"{model_id_slug}/result",
                    result_dir,
                    include=[fname],
                )
                local_pth = result_dir / fname
                if local_pth.is_file() and local_pth.stat().st_size > 0:
                    return local_pth
    return None


@hydra.main(version_base=None, config_path="pkg://wazobia_bench.recipes", config_name="languages/yoruba")
def evaluate(cfg: base.EvaluationCFG) -> Mapping[str, float]:
    model = setup_model(cfg.model, cfg.eval_ds.sample_rate)
    num_params = sum(p.numel() for p in model.parameters())
    checkpoint_size_mb = get_checkpoint_size_mb(cfg.model.model_id)
    datamodules = setup_datamodule(cfg.eval_ds, cfg.model.batch_size)
    exp_manager = setup_exp(cfg.exp_manager, cfg.source, ds_id=cfg.eval_ds.repo_path)
    eval_module = setup_evaluator(cfg.evaluator)

    metrics_computed = {}
    evaluated_slices: list[str] = []
    evaluated_languages: list[str] = []
    requested_batch_size = int(cfg.model.batch_size)
    current_bs = requested_batch_size
    effective_batch_size = requested_batch_size
    adaptive_bs = bool(getattr(cfg.evaluator, "adaptive_batch_size", True))
    skip_if_exists = bool(getattr(cfg.exp_manager, "skip_if_exists", False))
    result_dir = getattr(exp_manager, "result_path", exp_manager.out_dir / "result")
    model_id_slug = cfg.model.model_id.strip("/").replace("/", "--")
    bucket_id = getattr(cfg.exp_manager, "hf_results_repo", None)
    remote_result_files = (
        list_bucket_result_files(bucket_id, model_id_slug)
        if skip_if_exists and bucket_id
        else set()
    )

    for slice_name, slice_dm in datamodules.items():
        slice_cfg = cfg.eval_ds.hf_data_cfg[slice_name]
        lang_id = slice_cfg["lang_id"]
        if cfg.model.coverage is not None and lang_id not in cfg.model.coverage:
            if cfg.model.skip_uncovered:
                print(f"[SKIP] {slice_name} (lang {lang_id} not in model.coverage)")
                continue

        existing_pth = (
            _resolve_existing_slice_path(
                slice_name,
                result_dir=result_dir,
                bucket_id=bucket_id,
                model_id_slug=model_id_slug,
                remote_files=remote_result_files,
            )
            if skip_if_exists
            else None
        )
        if existing_pth is not None:
            preds, refs, total_audio_samples, total_infer_sec, _ = _load_slice_records(existing_pth)
            if preds:
                print(f"[SKIP] {slice_name} (raw results already exist at {existing_pth})")
                total_audio_sec = total_audio_samples / cfg.eval_ds.sample_rate
                cur_metrics = copy(cfg.metrics)
                if "ter" in cur_metrics and not slice_cfg.get("has_tones", False):
                    cur_metrics.remove("ter")
                if "rtfx" in cur_metrics and total_infer_sec <= 0:
                    cur_metrics.remove("rtfx")
                cur_metrics_computed = compute_slice_metrics(
                    slice_name,
                    preds=preds,
                    refs=refs,
                    total_audio_sec=total_audio_sec,
                    total_infer_sec=total_infer_sec,
                    requested_metrics=cur_metrics,
                    norm_cfg=cfg.eval_ds.normalize,
                    lang_id=lang_id,
                    post_cfg=getattr(cfg.model, "post_prediction", None),
                )
                metrics_computed |= cur_metrics_computed
                evaluated_slices.append(slice_name)
                evaluated_languages.append(lang_id)
                continue

        if current_bs != requested_batch_size:
            slice_dm = ASRSliceDataModule(slice_cfg, cfg.eval_ds, current_bs)

        batch_outputs, slice_bs = _predict_with_backoff(
            eval_module=eval_module,
            model=model,
            slice_name=slice_name,
            slice_dm=slice_dm,
            slice_cfg=slice_cfg,
            ds_cfg=cfg.eval_ds,
            initial_bs=current_bs,
            adaptive_batch_size=adaptive_bs,
        )
        current_bs = slice_bs
        effective_batch_size = min(effective_batch_size, slice_bs)
        evaluated_slices.append(slice_name)
        evaluated_languages.append(lang_id)

        preds, refs = [], []
        total_audio_sec, total_infer_sec = 0.0, 0.0
        for out in batch_outputs:
            preds.extend(out["predictions"])
            refs.extend(out["references"])
            total_audio_sec += sum(out["audio_lengths"]) / cfg.eval_ds.sample_rate
            total_infer_sec += out["inference_time"]

        cur_metrics = copy(cfg.metrics)
        if "ter" in cur_metrics and not slice_cfg.get("has_tones", False):
            cur_metrics.remove("ter")

        cur_metrics_computed = compute_slice_metrics(
            slice_name,
            preds=preds,
            refs=refs,
            total_audio_sec=total_audio_sec,
            total_infer_sec=total_infer_sec,
            requested_metrics=cur_metrics,
            norm_cfg=cfg.eval_ds.normalize,
            lang_id=lang_id,
            post_cfg=getattr(cfg.model, "post_prediction", None),
        )
        metrics_computed |= cur_metrics_computed
        exp_manager.log_result(slice_name, batch_outputs)

    cur_metrics_computed = compute_aggregate(
        metrics_computed,
        group_by=cfg.aggregates.group_by,
        overall=cfg.aggregates.overall,
    )
    exp_manager.log_metrics(exp_manager.ds_id, cur_metrics_computed)
    exp_manager.log_metadata(
        cfg.model,
        evaluated_slices,
        evaluated_languages,
        requested_batch_size=requested_batch_size,
        effective_batch_size=effective_batch_size,
        num_params=num_params,
        checkpoint_size_mb=checkpoint_size_mb,
        normalizer_version=NORMALIZER_VERSION,
    )

    if cfg.exp_manager.push_to_hub:
        model_id_slug = cfg.model.model_id.strip("/").replace("/", "--")
        upload_to_bucket(cfg.exp_manager.hf_results_repo, exp_manager.out_dir, model_id_slug, exclude=["*.bak"])
        if cfg.exp_manager.push_to_model_repo:
            result_pth = exp_manager.result_path if getattr(cfg.exp_manager, "publish_results", False) else None
            upload_run(cfg.model.model_id, exp_manager.metric_pth, "model", result_pth)

    return metrics_computed

## setups
# setup structured dataclass schema
# setup model, returns model obj#
# setup dataloader for ds
# setup metrics
# setup aggregates
# setup exp_manager
# reorganize setting up evaluator
# ter
# aggregator
# push to hub
# entrypoints:
    # via sh similar to how open asr did their
    # via modal, which is what I will be mainly using
    # support for hf container and jobs
    # on a kaggle notebook






if __name__ == "__main__":
    evaluate()