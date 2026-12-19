import os
import re
from collections.abc import Collection
import omegaconf
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, list_bucket_tree, sync_bucket, upload_file, upload_folder
from huggingface_hub.constants import HF_HUB_CACHE

from wazobia_bench.utils import read_json, save_json

_WEIGHT_SUFFIXES = (".safetensors", ".nemo", ".bin", ".pt", ".pth", ".ckpt")
_VARIANT_RE = re.compile(r"\.(?:fp32|fp16|bf16)(?:-|\.)")
_ADAPTER_RE = re.compile(r"^adapter\.([^.]+)\.")
_PARAM_BADGE_RE = re.compile(r"Params-(\d+(?:\.\d+)?)([BMK])\b", re.IGNORECASE)
_PARAM_PROSE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*([BMK])\s+parameters?\b", re.IGNORECASE)
_UNIT_MULTIPLIER = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}


def _select_weight_names(
    names: list[str],
    active_adapters: Collection[str] | None = None,
) -> list[str]:
    safetensors = [n for n in names if n.endswith(".safetensors")]
    candidates = safetensors if safetensors else [n for n in names if n.endswith(_WEIGHT_SUFFIXES)]
    non_variant = [n for n in candidates if not _VARIANT_RE.search(Path(n).name)]
    if non_variant:
        candidates = non_variant
    base_weights = [n for n in candidates if not _ADAPTER_RE.match(Path(n).name)]
    if not base_weights:
        return candidates
    if not active_adapters:
        return base_weights
    adapter_set = set(active_adapters)
    selected = list(base_weights)
    for n in candidates:
        m = _ADAPTER_RE.match(Path(n).name)
        if m and m.group(1) in adapter_set:
            selected.append(n)
    return selected


def _parse_params_from_readme(text: str) -> int | None:
    for pattern in (_PARAM_BADGE_RE, _PARAM_PROSE_RE):
        match = pattern.search(text)
        if match:
            val = float(match.group(1))
            mult = _UNIT_MULTIPLIER[match.group(2).upper()]
            return int(round(val * mult))
    return None


def get_model_num_params(model_id: str) -> int | None:
    """Resolve parameter count via Hugging Face API metadata without downloading weights."""
    local_dir = Path(model_id)
    if local_dir.is_dir():
        readme = local_dir / "README.md"
        if readme.is_file():
            return _parse_params_from_readme(readme.read_text(encoding="utf-8", errors="ignore"))
        return None
    try:
        info = HfApi().model_info(model_id, files_metadata=True)
        safetensors_info = getattr(info, "safetensors", None)
        total = getattr(safetensors_info, "total", None)
        if total:
            return int(total)
        siblings = info.siblings or []
        if any(s.rfilename == "README.md" for s in siblings):
            readme_pth = hf_hub_download(repo_id=model_id, filename="README.md")
            return _parse_params_from_readme(Path(readme_pth).read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None
    return None


def get_checkpoint_size_mb(
    model_id: str,
    active_adapters: Collection[str] | None = None,
) -> float | None:
    local_dir = Path(model_id)
    if local_dir.is_dir():
        files = [p for p in local_dir.rglob("*") if p.is_file() and p.name.endswith(_WEIGHT_SUFFIXES)]
        selected = set(_select_weight_names([str(p) for p in files], active_adapters))
        total_bytes = sum(p.stat().st_size for p in files if str(p) in selected)
        return round(total_bytes / (1024 * 1024), 2) if total_bytes > 0 else None

    cache_snapshots = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if cache_snapshots.is_dir():
        snapshots = sorted(cache_snapshots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        for snap in snapshots:
            if not snap.is_dir():
                continue
            files = [p for p in snap.rglob("*") if p.is_file() and p.name.endswith(_WEIGHT_SUFFIXES)]
            if files:
                selected = set(_select_weight_names([str(p.relative_to(snap)) for p in files], active_adapters))
                seen_blobs: set[str] = set()
                total_bytes = 0
                for p in files:
                    if str(p.relative_to(snap)) not in selected:
                        continue
                    real = os.path.realpath(p)
                    if real not in seen_blobs and os.path.exists(real):
                        seen_blobs.add(real)
                        total_bytes += os.path.getsize(real)
                if total_bytes > 0:
                    return round(total_bytes / (1024 * 1024), 2)

    try:
        info = HfApi().model_info(model_id, files_metadata=True)
        siblings = info.siblings or []
        names = [s.rfilename for s in siblings if s.rfilename.endswith(_WEIGHT_SUFFIXES)]
        selected = set(_select_weight_names(names, active_adapters))
        total_bytes = sum((s.size or 0) for s in siblings if s.rfilename in selected)
        return round(total_bytes / (1024 * 1024), 2) if total_bytes > 0 else None
    except Exception:
        return None


def upload_to_bucket(bucket_id: str, local_dir: str | Path, prefix: str = "", exclude: list[str] | None = None):
    clean_prefix = prefix.strip("/")
    dest = f"hf://buckets/{bucket_id}/{clean_prefix}" if clean_prefix else f"hf://buckets/{bucket_id}"
    return sync_bucket(source=str(local_dir), dest=dest, exclude=exclude)


def download_from_bucket(bucket_id: str, prefix: str, local_dir: str | Path, include: list[str] | None = None):
    clean_prefix = prefix.strip("/")
    source = f"hf://buckets/{bucket_id}/{clean_prefix}" if clean_prefix else f"hf://buckets/{bucket_id}"
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    return sync_bucket(source=source, dest=str(local_dir), include=include)


def list_bucket_result_files(bucket_id: str, prefix: str) -> set[str]:
    """List filenames under `<prefix>/result` in an HF storage bucket."""
    clean_prefix = prefix.strip("/")
    result_prefix = f"{clean_prefix}/result" if clean_prefix else "result"
    try:
        entries = list_bucket_tree(bucket_id, prefix=result_prefix, recursive=False)
        return {Path(e.path).name for e in entries if getattr(e, "type", None) == "file"}
    except Exception:
        return set()


# upload by pull req
def upload_run(repo_id,metrics_pth: str | Path, repo_type: str, result_pth: str | Path | None = None):
    try:
        existing_eval_result = hf_hub_download(
            repo_id=repo_id,
            filename="wazobia-asr-leaderboard.yaml",
            subfolder=".eval_results/",
            repo_type=repo_type
        )
    except Exception:
        existing_eval_result = None
    if existing_eval_result is not None:
        stored_hf = omegaconf.OmegaConf.load(existing_eval_result)
        stored_local = omegaconf.OmegaConf.load(metrics_pth)
        unified = {}
        for task in list(stored_hf) + list(stored_local):
            unified[task["dataset"]["task_id"]] = task
        omegaconf.OmegaConf.save(list(unified.values()), metrics_pth)

    upload_file(
        path_or_fileobj=metrics_pth,
        repo_id=repo_id,
        path_in_repo=".eval_results/wazobia-asr-leaderboard.yaml",
        repo_type=repo_type,
        commit_message="Generated YAML file for Wazobia-ASR",
        create_pr=True
    )

    if result_pth:
        result_dir = Path(result_pth)
        local_metadata_pth = result_dir / "metadata.json"
        if local_metadata_pth.exists():
            try:
                existing_metadata = hf_hub_download(
                    repo_id=repo_id,
                    filename="metadata.json",
                    subfolder="eval_results/wazobia-asr-eval-results",
                    repo_type=repo_type,
                )
            except Exception:
                existing_metadata = None

            if existing_metadata is not None:
                remote_meta = read_json(existing_metadata)
                local_meta = read_json(local_metadata_pth)
                local_meta["evaluated_slices"] = sorted(
                    set(remote_meta.get("evaluated_slices", []))
                    | set(local_meta.get("evaluated_slices", []))
                )
                local_meta["evaluated_languages"] = sorted(
                    set(remote_meta.get("evaluated_languages", []))
                    | set(local_meta.get("evaluated_languages", []))
                )
                save_json(local_metadata_pth, local_meta)

        upload_folder(
            repo_id=repo_id,
            folder_path=result_dir,
            path_in_repo="eval_results/wazobia-asr-eval-results",
            repo_type=repo_type,
            commit_message="Model result per slice",
            create_pr=True
        )