import omegaconf
from pathlib import Path

from huggingface_hub import hf_hub_download, sync_bucket, upload_file, upload_folder

from wazobia_bench.utils import read_json, save_json


def upload_to_bucket(bucket_id: str, local_dir: str | Path, prefix: str = ""):
    clean_prefix = prefix.strip("/")
    dest = f"hf://buckets/{bucket_id}/{clean_prefix}" if clean_prefix else f"hf://buckets/{bucket_id}"
    return sync_bucket(source=str(local_dir), dest=dest)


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