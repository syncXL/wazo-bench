from typing import Any

from collections.abc import Mapping
from wazobia_bench.models import arch as _arch  # noqa: F401
from wazobia_bench.models.backend import ARCH_REGISTRY
from wazobia_bench.schema import base


def load_model(
    model_id: str,
    arch: str,
    sample_rate: int,
    backend: str,
    generation_cfg: Mapping[str, Any],
    dtype: str = "bfloat16",
):
    model = ARCH_REGISTRY[(backend, arch)](
        model_id,
        sample_rate,
        dtype=dtype,
        **generation_cfg,
    )
    return model


def setup_model(cfg: base.ModelCFG, sample_rate):
    generation_cfg = cfg.generation or {}
    coverage = getattr(cfg, "coverage", None)
    use_adapter = getattr(cfg, "use_adapter", False)
    dtype = getattr(cfg, "dtype", "bfloat16")
    model = ARCH_REGISTRY[(cfg.backend, cfg.arch)](
        cfg.model_id,
        sample_rate,
        coverage=coverage,
        use_adapter=use_adapter,
        dtype=dtype,
        **generation_cfg,
    )
    return model