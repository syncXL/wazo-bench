import hydra
from collections.abc import Mapping
from copy import copy
from omegaconf import DictConfig, OmegaConf
from lightning import Trainer


from wazobia_bench.models.setup import setup_model
from wazobia_bench.data.dm import setup_datamodule
from wazobia_bench.exp_manager import setup_exp
from wazobia_bench.hf import upload_run, upload_to_bucket
from wazobia_bench.metrics.setup import compute_slice_metrics, compute_aggregate
from wazobia_bench.evaluator.setup import setup_evaluator
from wazobia_bench.schema import base


@hydra.main(version_base=None, config_path="../../recipes", config_name="languages/yoruba.yaml")
def evaluate(cfg: base.EvaluationCFG) -> Mapping[str, float]:
    model = setup_model(cfg.model, cfg.eval_ds.sample_rate)
    datamodules = setup_datamodule(cfg.eval_ds, cfg.model.batch_size)
    exp_manager = setup_exp(cfg.exp_manager, cfg.source, ds_id=cfg.eval_ds.repo_path)
    eval_module = setup_evaluator(cfg.evaluator)

    metrics_computed = {}
    evaluated_slices: list[str] = []
    evaluated_languages: list[str] = []

    for slice_name, slice_dm in datamodules.items():
        slice_cfg = cfg.eval_ds.hf_data_cfg[slice_name]
        lang_id = slice_cfg["lang_id"]
        if cfg.model.coverage is not None and lang_id not in cfg.model.coverage:
            if cfg.model.skip_uncovered:
                print(f"[SKIP] {slice_name} (lang {lang_id} not in model.coverage)")
                continue

        batch_outputs = eval_module.predict(model, dm=slice_dm)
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
        )
        metrics_computed |= cur_metrics_computed
        exp_manager.log_result(slice_name, batch_outputs)

    cur_metrics_computed = compute_aggregate(
        metrics_computed,
        group_by=cfg.aggregates.group_by,
        overall=cfg.aggregates.overall,
    )
    exp_manager.log_metrics(exp_manager.ds_id, cur_metrics_computed)
    exp_manager.log_metadata(cfg.model, evaluated_slices, evaluated_languages)

    if cfg.exp_manager.push_to_hub:
        model_id_slug = cfg.model.model_id.strip("/").replace("/", "--")
        upload_to_bucket(cfg.exp_manager.hf_results_repo, exp_manager.out_dir, model_id_slug)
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