import sys
from dataclasses import dataclass, field
from typing import Any

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from enum import Enum

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)

from hydra.core.config_store import ConfigStore

class ModelBackend(StrEnum):
    TRANSFORMERS = "transformers"
    NEMO = "nemo"

class ModelArchEnum(StrEnum):
    WHISPER = "whisper"
    NEMO = "nemo"
    PARAKEET = "parakeet"
    WAV2VEC2 = "wav2vec2"
    OMNIASRLLM = "omniasrllm"
    SEAMLESS = "seamless"
    

@dataclass
class NormCFG:
    remove_digits: bool
    preserve_diacritics: bool

@dataclass
class PostPredictionCFG:
    strip_text: list[str] = field(default_factory=list)
    strip_regex: list[str] = field(default_factory=list)


@dataclass
class ModelCFG:
    model_id: str
    arch: ModelArchEnum
    dir: str
    backend: ModelBackend
    dtype: str
    trust_remote_code: bool
    batch_size: int
    generation: dict[str, Any] | None = None
    coverage: dict[str, str] | None = None
    skip_uncovered: bool = False
    use_adapter: bool = False
    post_prediction: PostPredictionCFG = field(default_factory=PostPredictionCFG)

@dataclass
class DatasetCFG:
    sample_rate: int
    streaming: bool
    pin_memory: bool
    num_workers: int
    normalize: NormCFG
    repo_path: str
    audio_key: str
    text_key: str
    hf_data_cfg: dict[str, dict[str, Any]]

@dataclass
class ManagerCFG:
    log_result: bool
    publish_results: bool
    resume: bool
    output_dir: str
    push_to_hub: bool
    push_to_model_repo: bool
    hf_results_repo: str
    skip_if_exists: bool = False

@dataclass
class LightningCFG:
    accelerator: str
    devices: str
    strategy: str
    enable_progress_bar: bool
    precision: str
    backend: str = "lightning"
    adaptive_batch_size: bool = True

@dataclass
class ApiCFG:
    backend: str = "api"
    adaptive_batch_size: bool = True

@dataclass
class SourceCFG:
    url: str
    name: str
    user: str

@dataclass
class AggregateCFG:
    group_by: list[str]
    overall: bool

@dataclass
class EvaluationCFG:
    model: ModelCFG
    source: SourceCFG
    eval_ds: DatasetCFG
    metrics: list[str]
    aggregates: AggregateCFG
    exp_manager: ManagerCFG
    evaluator: Any

cs = ConfigStore.instance()
cs.store(name="eval_config", node=EvaluationCFG)
cs.store(group="evaluator", name="lightning", node=LightningCFG)
cs.store(group="evaluator", name="api", node=ApiCFG)
