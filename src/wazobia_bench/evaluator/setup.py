import abc
from collections.abc import Sequence
from typing import Any

from lightning.pytorch import Trainer

from wazobia_bench.schema import base

EVAL_REGISTRY: dict[str, type["BaseEval"]] = {}


def register_eval(backend: str):
    def wrapper(cls):
        EVAL_REGISTRY[backend] = cls
        return cls

    return wrapper



class BaseEval(abc.ABC):

    @abc.abstractmethod
    def __init__(self) -> None:
        ...


    @abc.abstractmethod
    def predict(self, model, dm) -> Sequence[Any]:
        ...

@register_eval("lightning")
class LightningEval(BaseEval):

    def __init__(self, cfg: base.LightningCFG) -> None:
        self.trainer = Trainer(
        accelerator=cfg.accelerator,
        devices=cfg.devices,
        strategy=cfg.strategy,
        precision=cfg.precision,
        enable_progress_bar=cfg.enable_progress_bar
        )

    def predict(self, model, dm) -> Sequence[Any]:
        return self.trainer.predict(model, dataloaders=dm) or []

def setup_evaluator(cfg) -> BaseEval:
    backend = cfg.get("backend", "lightning") if hasattr(cfg, "get") else getattr(cfg, "backend", "lightning")
    if backend not in EVAL_REGISTRY:
        raise ValueError(
            f"Unknown evaluator backend {backend!r}; available backends: {sorted(EVAL_REGISTRY.keys())}"
        )
    return EVAL_REGISTRY[backend](cfg)