%%writefile /kaggle/working/wazo-bench/src/arch/parakeet.py
import nemo.collections.asr as nemo_asr
from omegaconf import open_dict
from ekko_bench.adapters import model
from ekko_bench.domain.config import SliceConfig


class Parakeet(model.BaseModel):
    def __init__(self, model_id: str, device: str = "cuda"):
        cfg = nemo_asr.models.ASRModel.from_pretrained(model_id, return_config=True)
        with open_dict(cfg):
            if "loss" in cfg and "loss_name" in cfg.loss:
                cfg.loss.loss_name = "default"

        self.model = nemo_asr.models.ASRModel.from_pretrained(
            model_id,
            override_config_path=cfg,
            map_location=device,
        )
        self.model.eval()
        super().__init__(model_id=model_id, device=device)

    def __call__(self, inputs, metadata: SliceConfig):
        transcripts = self.model.transcribe(inputs, batch_size=16)
        return transcripts