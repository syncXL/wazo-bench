from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
from huggingface_hub import hf_hub_download

from wazobia_bench.schema import base
from wazobia_bench.utils import read_json, save_json, save_jsonl



class ExpManager:
    def __init__(self, log_result: bool, output_dir: str, source_cfg: base.SourceCFG, ds_id: str) -> None:
        self.ds_id = ds_id
        eval_cfg = hf_hub_download(
            self.ds_id,
            filename="eval.yaml",
            repo_type="dataset",
        )
        self.tasks = OmegaConf.load(eval_cfg)
        self.tasks = [task["id"] for task in getattr(self.tasks, "tasks")]
        self.source = source_cfg
        self.save_predictions = log_result
        self.out_dir = Path(output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if log_result:
            self.result_path = self.out_dir / "result"
            self.result_path.mkdir(parents=True, exist_ok=True)
            self.metadata_pth = self.result_path / "metadata.json"
        else:
            self.metadata_pth = self.out_dir / "metadata.json"
        self.metric_pth = self.out_dir / ".eval_results/wazobia-asr-leaderboard.yaml"
        self.metric_pth.parent.mkdir(parents=True, exist_ok=True)

    def _format_result(self, ds_id: str, task_id: str, value: float):
        date = datetime.now().strftime(format="%Y-%m-%d")
        source_data = (
            asdict(self.source)
            if is_dataclass(self.source) and not isinstance(self.source, type)
            else OmegaConf.to_container(self.source, resolve=True)
            if OmegaConf.is_config(self.source)
            else dict(self.source)
        )
        return {
            "dataset": {
                "id": ds_id,
                "task_id": task_id,
            },
            "value": float(value),
            "date": date,
            "source": source_data,
        }

    def log_result(self, slice_name: str, result: Sequence[dict[str, Any]]) -> None:
        if self.save_predictions:
            records = [
                {
                    "prediction": pred,
                    "reference": ref,
                    "audio_length": audio_len,
                    "language": batch.get("language"),
                }
                for batch in result
                for pred, ref, audio_len in zip(
                    batch["predictions"],
                    batch["references"],
                    batch["audio_lengths"],
                )
            ]
            slice_results = self.result_path / f"{slice_name}.jsonl"
            slice_results.parent.mkdir(exist_ok=True, parents=True)
            save_jsonl(slice_results, records)

    def log_metrics(self, ds_id: str, metrics: Mapping[str, float]):
        metric_results = []
        for task_id, value in metrics.items():
            if task_id not in self.tasks:
                print(f"WARNING:  {task_id} not recognized as one of the {self.ds_id} task ids")

            metric_results.append(self._format_result(ds_id, task_id, value))

        stored_metrics_obj = OmegaConf.load(self.metric_pth) if self.metric_pth.exists() else []
        if len(stored_metrics_obj) == 0:
            stored_metrics = metric_results
        else:
            stored_metrics = stored_metrics_obj + OmegaConf.create(metric_results)  # type: ignore

        OmegaConf.save(stored_metrics, self.metric_pth)

    def log_metadata(
        self,
        model_cfg: base.ModelCFG,
        evaluated_slices: Sequence[str],
        evaluated_languages: Sequence[str],
    ) -> None:
        raw_coverage = getattr(model_cfg, "coverage", None)
        if raw_coverage is None:
            coverage_map = None
            declared_coverage = None
        else:
            coverage_map = (
                OmegaConf.to_container(raw_coverage, resolve=True)
                if OmegaConf.is_config(raw_coverage)
                else dict(raw_coverage)
            )
            declared_coverage = list(coverage_map.keys())

        existing = read_json(self.metadata_pth) if self.metadata_pth.exists() else {}
        merged_slices = sorted(set(existing.get("evaluated_slices", [])) | set(evaluated_slices))
        merged_languages = sorted(set(existing.get("evaluated_languages", [])) | set(evaluated_languages))

        metadata = {
            "model_id": str(model_cfg.model_id),
            "arch": str(model_cfg.arch),
            "backend": str(model_cfg.backend),
            "declared_coverage": declared_coverage,
            "coverage_map": coverage_map,
            "skip_uncovered": bool(getattr(model_cfg, "skip_uncovered", False)),
            "evaluated_slices": merged_slices,
            "evaluated_languages": merged_languages,
            "last_updated": datetime.now().strftime(format="%Y-%m-%d"),
        }
        self.metadata_pth.parent.mkdir(parents=True, exist_ok=True)
        save_json(self.metadata_pth, metadata)


def setup_exp(cfg: base.ManagerCFG, source_cfg: base.SourceCFG, ds_id: str):
    return ExpManager(log_result=cfg.log_result, output_dir=cfg.output_dir, source_cfg=source_cfg, ds_id=ds_id)
    