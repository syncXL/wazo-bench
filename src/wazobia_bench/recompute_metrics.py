"""Offline zero-GPU metric recomputation from saved raw slice predictions."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from wazobia_bench.hf import (
    download_from_bucket,
    get_checkpoint_size_mb,
    get_model_num_params,
    upload_to_bucket,
)
from wazobia_bench.metrics.setup import compute_aggregate, compute_slice_metrics
from wazobia_bench.normalize import NORMALIZER_VERSION
from wazobia_bench.utils import read_json, save_json

_RECIPES_DIR = Path(__file__).resolve().parent / "recipes"


def _load_slice_records(path: Path) -> tuple[list[str], list[str], float, float, str | None]:
    preds: list[str] = []
    refs: list[str] = []
    total_audio_samples = 0.0
    total_infer_sec = 0.0
    inferred_lang: str | None = None

    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                preds.append(str(row["prediction"]))
                refs.append(str(row["reference"]))
                total_audio_samples += float(row.get("audio_length", 0.0))
                total_infer_sec += float(row.get("inference_time", 0.0))
                if inferred_lang is None and row.get("language"):
                    inferred_lang = str(row["language"])
    elif path.suffix == ".json":
        batches = read_json(path)
        if isinstance(batches, list):
            for batch in batches:
                preds.extend(str(p) for p in batch.get("predictions", []))
                refs.extend(str(r) for r in batch.get("references", []))
                total_audio_samples += sum(float(x) for x in batch.get("audio_lengths", []))
                total_infer_sec += float(batch.get("inference_time", 0.0))
                if inferred_lang is None and batch.get("language"):
                    inferred_lang = str(batch["language"])

    return preds, refs, total_audio_samples, total_infer_sec, inferred_lang


def _find_metadata_path(run_dir: Path) -> Path:
    result_meta = run_dir / "result" / "metadata.json"
    if result_meta.exists() or (run_dir / "result").is_dir():
        return result_meta
    return run_dir / "metadata.json"


def _backup_file(path: Path) -> Path | None:
    if not path.exists():
        return None
    bak_path = Path(f"{path}.bak")
    shutil.copy2(path, bak_path)
    return bak_path


def _extract_previous_leaderboard(
    metric_pth: Path,
    known_slices: set[str] | None = None,
) -> tuple[float | None, dict[str, Any] | None, dict[str, float]]:
    if not metric_pth.exists():
        return None, None, {}
    entries = OmegaConf.to_container(OmegaConf.load(metric_pth), resolve=True)
    if not isinstance(entries, list):
        return None, None, {}
    prev_rtfx: float | None = None
    prev_source: dict[str, Any] | None = None
    prev_slice_metrics: dict[str, float] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        ds = entry.get("dataset") or {}
        task_id = str(ds.get("task_id") or "")
        val = entry.get("value")
        if task_id == "rtfx" and val is not None:
            prev_rtfx = float(val)
        elif task_id and val is not None and "_" in task_id:
            slice_name = task_id.rsplit("_", 1)[0]
            if (known_slices and slice_name in known_slices) or (
                "_" in slice_name and not task_id.startswith("mean_")
            ):
                prev_slice_metrics[task_id] = float(val)
        if prev_source is None and isinstance(entry.get("source"), Mapping):
            prev_source = dict(entry["source"])
    return prev_rtfx, prev_source, prev_slice_metrics


def _resolve_source_dict(cfg: Any, prev_source: dict[str, Any] | None, model_id: str) -> dict[str, str]:
    try:
        src = OmegaConf.to_container(cfg.source, resolve=True)
        if isinstance(src, Mapping) and all(v and v != "???" for v in src.values()):
            return {str(k): str(v) for k, v in src.items()}
    except Exception:
        pass
    if prev_source:
        return {str(k): str(v) for k, v in prev_source.items()}
    user = model_id.split("/", 1)[0] if "/" in model_id else "unknown"
    name = model_id.split("/", 1)[-1]
    return {
        "url": f"https://huggingface.co/api/models/{model_id}",
        "name": name,
        "user": user,
    }


def _resolve_active_adapters(existing_meta: Mapping[str, Any], evaluated_languages: Sequence[str] = ()) -> list[str] | None:
    cov_map = existing_meta.get("coverage_map")
    if isinstance(cov_map, Mapping):
        return [str(v) for v in cov_map.values()]
    langs = existing_meta.get("evaluated_languages") or evaluated_languages
    return [str(l) for l in langs] if langs else None


def backfill_run_metadata(run_dir: str | Path, model_id: str | None = None) -> dict[str, Any]:
    """Backfill missing num_params and checkpoint_size_mb in metadata.json with .bak backup."""
    run_path = Path(run_dir)
    metadata_pth = _find_metadata_path(run_path)
    existing_meta = read_json(metadata_pth) if metadata_pth.exists() else {}
    resolved_model_id = str(existing_meta.get("model_id") or model_id or "unknown")
    updated_meta = dict(existing_meta)
    if resolved_model_id != "unknown":
        updated_meta.setdefault("model_id", resolved_model_id)
        if updated_meta.get("num_params") is None:
            num_params = get_model_num_params(resolved_model_id)
            if num_params is not None:
                updated_meta["num_params"] = num_params
        if updated_meta.get("checkpoint_size_mb") is None:
            ckpt_mb = get_checkpoint_size_mb(
                resolved_model_id,
                active_adapters=_resolve_active_adapters(updated_meta),
            )
            if ckpt_mb is not None:
                updated_meta["checkpoint_size_mb"] = ckpt_mb
    _backup_file(metadata_pth)
    metadata_pth.parent.mkdir(parents=True, exist_ok=True)
    save_json(metadata_pth, updated_meta)
    return updated_meta


def recompute_run(
    run_dir: str | Path,
    cfg: Any,
    slices: Sequence[str] | None = None,
    langs: Sequence[str] | None = None,
) -> tuple[Mapping[str, float], dict[str, Any]]:
    run_path = Path(run_dir)
    result_dir = run_path / "result" if (run_path / "result").is_dir() else run_path
    metric_pth = run_path / ".eval_results" / "wazobia-asr-leaderboard.yaml"
    metadata_pth = _find_metadata_path(run_path)

    existing_meta = read_json(metadata_pth) if metadata_pth.exists() else {}
    known_slices = set(existing_meta.get("evaluated_slices", [])) | set(cfg.eval_ds.hf_data_cfg.keys())
    prev_rtfx, prev_source, prev_slice_metrics = _extract_previous_leaderboard(metric_pth, known_slices)

    slice_files: dict[str, Path] = {}
    for ext in ("*.json", "*.jsonl"):
        for p in sorted(result_dir.glob(ext)):
            if p.name in {"metadata.json", "metadata.json.bak"} or p.name.endswith(".bak"):
                continue
            slice_files[p.stem] = p

    if not slice_files:
        raise FileNotFoundError(f"No raw slice prediction files (.jsonl/.json) found in {result_dir}")

    slice_filter = set(slices) if slices else None
    lang_filter = set(langs) if langs else None
    is_partial = bool(slice_filter or lang_filter)

    sample_rate = int(cfg.eval_ds.sample_rate)
    post_cfg = getattr(cfg.model, "post_prediction", None)
    metrics_computed: dict[str, float] = {}
    evaluated_slices: list[str] = []
    evaluated_languages: list[str] = []

    for slice_name, slice_path in sorted(slice_files.items()):
        if slice_filter and slice_name not in slice_filter:
            continue
        slice_cfg = cfg.eval_ds.hf_data_cfg.get(slice_name, {})
        guess_lang = str(slice_cfg.get("lang_id") or slice_name.rsplit("_", 1)[-1])
        if lang_filter and guess_lang not in lang_filter:
            continue

        preds, refs, total_samples, total_infer_sec, inferred_lang = _load_slice_records(slice_path)
        if not preds:
            continue

        lang_id = str(slice_cfg.get("lang_id") or inferred_lang or slice_name.rsplit("_", 1)[-1])
        if lang_filter and lang_id not in lang_filter:
            continue
        has_tones = bool(slice_cfg.get("has_tones", False))

        cur_metrics = [str(m) for m in cfg.metrics]
        if "ter" in cur_metrics and not has_tones:
            cur_metrics.remove("ter")
        if "rtfx" in cur_metrics and total_infer_sec <= 0:
            cur_metrics.remove("rtfx")

        cur_computed = compute_slice_metrics(
            slice_name,
            preds=preds,
            refs=refs,
            total_audio_sec=total_samples / sample_rate,
            total_infer_sec=total_infer_sec,
            requested_metrics=cur_metrics,
            norm_cfg=cfg.eval_ds.normalize,
            lang_id=lang_id,
            post_cfg=post_cfg,
        )
        metrics_computed |= cur_computed
        evaluated_slices.append(slice_name)
        evaluated_languages.append(lang_id)

    if not metrics_computed:
        raise ValueError(f"No matching slices found to recompute (slices={slices}, langs={langs})")

    aggregate_input = (prev_slice_metrics | metrics_computed) if is_partial else metrics_computed
    all_metrics = dict(
        compute_aggregate(
            aggregate_input,
            group_by=cfg.aggregates.group_by,
            overall=cfg.aggregates.overall,
        )
    )
    if "rtfx" in cfg.metrics and "rtfx" not in all_metrics and prev_rtfx is not None:
        all_metrics["rtfx"] = prev_rtfx

    cfg_model_id = None if OmegaConf.is_missing(cfg.model, "model_id") else cfg.model.model_id
    model_id = str(existing_meta.get("model_id") or cfg_model_id or "unknown")
    ds_id = str(cfg.eval_ds.repo_path)
    date_str = datetime.now().strftime("%Y-%m-%d")
    source_dict = _resolve_source_dict(cfg, prev_source, model_id)

    leaderboard_entries = [
        {
            "dataset": {"id": ds_id, "task_id": task_id},
            "value": float(value),
            "date": date_str,
            "source": source_dict,
        }
        for task_id, value in sorted(all_metrics.items())
    ]

    _backup_file(metric_pth)
    metric_pth.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(leaderboard_entries, metric_pth)

    _backup_file(metadata_pth)
    num_params = existing_meta.get("num_params")
    if num_params is None and model_id != "unknown":
        num_params = get_model_num_params(model_id)

    ckpt_mb = existing_meta.get("checkpoint_size_mb")
    if ckpt_mb is None and model_id != "unknown":
        ckpt_mb = get_checkpoint_size_mb(
            model_id,
            active_adapters=_resolve_active_adapters(existing_meta, evaluated_languages),
        )

    updated_meta = dict(existing_meta)
    updated_meta.update(
        {
            "model_id": model_id,
            "normalizer_version": NORMALIZER_VERSION,
            "evaluated_slices": sorted(set(existing_meta.get("evaluated_slices", [])) | set(evaluated_slices)),
            "evaluated_languages": sorted(
                set(existing_meta.get("evaluated_languages", [])) | set(evaluated_languages)
            ),
            "last_updated": date_str,
        }
    )
    if num_params is not None:
        updated_meta["num_params"] = num_params
    if ckpt_mb is not None:
        updated_meta["checkpoint_size_mb"] = ckpt_mb
    metadata_pth.parent.mkdir(parents=True, exist_ok=True)
    save_json(metadata_pth, updated_meta)

    return all_metrics, updated_meta


def parse_args(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Recompute wazobia-bench metrics offline from saved raw predictions."
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="Local run directory containing result/ and .eval_results/")
    parser.add_argument("--work-dir", type=Path, default=Path("outputs"), help="Staging directory when downloading from HF bucket")
    parser.add_argument("--model-id", type=str, default=None, help="Model ID (used to download/push HF bucket prefix)")
    parser.add_argument("--bucket-id", type=str, default=None, help="Override HF results bucket ID")
    parser.add_argument("--config-name", type=str, default="global", help="Hydra recipe name (default: global)")
    parser.add_argument("--slices", nargs="+", default=None, help="Optional slice names to recompute (e.g. afrispeech_pcm)")
    parser.add_argument("--lang", nargs="+", default=None, help="Optional language IDs to recompute (e.g. pcm)")
    parser.add_argument("--push", action="store_true", help="Sync recomputed metrics and metadata back to the HF bucket")
    return parser.parse_known_args(argv)


def main(argv: Sequence[str] | None = None) -> Mapping[str, float]:
    args, hydra_overrides = parse_args(argv)

    with initialize_config_dir(version_base=None, config_dir=str(_RECIPES_DIR)):
        cfg = compose(config_name=args.config_name, overrides=hydra_overrides)

    bucket_id = args.bucket_id or str(cfg.exp_manager.hf_results_repo)
    cfg_model_id = None if OmegaConf.is_missing(cfg.model, "model_id") else str(cfg.model.model_id)
    model_id = args.model_id or cfg_model_id

    if args.run_dir is not None:
        run_dir = Path(args.run_dir)
    elif model_id is not None:
        slug = model_id.strip("/").replace("/", "--")
        run_dir = Path(args.work_dir) / slug
        include: list[str] | None = None
        if args.slices or args.lang:
            include = ["result/metadata.json", "metadata.json", ".eval_results/wazobia-asr-leaderboard.yaml"]
            for s in args.slices or []:
                include.extend([f"result/{s}.jsonl", f"result/{s}.json", f"{s}.jsonl", f"{s}.json"])
            for l in args.lang or []:
                include.extend([f"result/*_{l}.jsonl", f"result/*_{l}.json", f"*_{l}.jsonl", f"*_{l}.json"])
        download_from_bucket(bucket_id, slug, run_dir, include=include)
    else:
        raise ValueError("Provide either --run-dir or --model-id (or model.model_id=<id>).")

    all_metrics, updated_meta = recompute_run(run_dir, cfg, slices=args.slices, langs=args.lang)
    print(
        f"Recomputed {len(all_metrics)} tasks across {len(updated_meta['evaluated_slices'])} slices "
        f"(normalizer_version={updated_meta['normalizer_version']})."
    )

    if args.push:
        resolved_model_id = model_id or updated_meta.get("model_id")
        if not resolved_model_id or resolved_model_id == "unknown":
            raise ValueError("Cannot determine model_id for --push.")
        slug = str(resolved_model_id).strip("/").replace("/", "--")
        upload_to_bucket(bucket_id, run_dir, slug, exclude=["*.bak"])
        print(f"Synced updated metrics and metadata to hf://buckets/{bucket_id}/{slug}")

    return all_metrics


if __name__ == "__main__":
    main()
