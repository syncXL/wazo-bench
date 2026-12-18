import io
import os
from collections.abc import Iterator, Mapping
from typing import Any

import soundfile
import torch
import torchaudio
from datasets import load_dataset
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from wazobia_bench.schema.base import DatasetCFG
from wazobia_bench.schema.data import ASRBatch


def _process_row(
    row: Mapping[str, Any],
    audio_key: str,
    text_key: str,
    target_sr: int,
) -> dict[str, Any]:
    audio = row[audio_key]
    if audio.get("array") is not None and audio.get("sampling_rate") is not None:
        waveform = torch.as_tensor(audio["array"], dtype=torch.float32)
        sr = int(audio["sampling_rate"])
    elif audio.get("bytes") is not None:
        data, sr = soundfile.read(io.BytesIO(audio["bytes"]), dtype="float32")
        waveform = torch.from_numpy(data)
    elif audio.get("path") is not None:
        try:
            waveform, sr = torchaudio.load(audio["path"])
            waveform = waveform.to(dtype=torch.float32)
        except ImportError:
            data, sr = soundfile.read(audio["path"], dtype="float32")
            waveform = torch.from_numpy(data)
    else:
        raise ValueError(f"Unsupported audio dict format with keys: {list(audio.keys())}")

    if waveform.ndim > 1:
        channel_dim = 0 if waveform.shape[0] <= waveform.shape[-1] else -1
        waveform = waveform.mean(dim=channel_dim)

    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)

    return {"waveform": waveform, "text": str(row[text_key])}


def collate_asr_batch(items: list[dict], language: str) -> ASRBatch:
    waveforms = [item["waveform"] for item in items]
    lengths = torch.tensor([w.shape[0] for w in waveforms], dtype=torch.long)
    max_len = int(lengths.max().item())

    padded = torch.zeros(len(waveforms), max_len, dtype=torch.float32)
    for i, w in enumerate(waveforms):
        padded[i, :w.shape[0]] = w

    return ASRBatch(
        audio_signal=padded,
        audio_lengths=lengths,
        references=[item["text"] for item in items],
        language=language,
    )


class HFSliceDataset(Dataset):
    def __init__(
        self,
        slice_cfg: Mapping[str, Any],
        target_sr: int = 16_000,
        streaming: bool = False,
    ) -> None:
        self.ds = load_dataset(
            path=slice_cfg["repo_path"],
            name=slice_cfg["name"],
            split=slice_cfg["split"],
            streaming=streaming,
        )

        self.audio_key = slice_cfg["audio_key"]
        self.text_key = slice_cfg["text_key"]
        self.target_sr = target_sr

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return _process_row(self.ds[idx], self.audio_key, self.text_key, self.target_sr)


class HFStreamingSliceDataset(IterableDataset):
    def __init__(
        self,
        slice_cfg: Mapping[str, Any],
        target_sr: int = 16_000,
        streaming: bool = True,
    ) -> None:
        self.ds = load_dataset(
            path=slice_cfg["repo_path"],
            name=slice_cfg["name"],
            split=slice_cfg["split"],
            streaming=streaming,
        )

        self.audio_key = slice_cfg["audio_key"]
        self.text_key = slice_cfg["text_key"]
        self.target_sr = target_sr

    def __iter__(self) -> Iterator[dict[str, Any]]:
        worker_info = get_worker_info()
        for idx, row in enumerate(self.ds):
            if worker_info is not None and idx % worker_info.num_workers != worker_info.id:
                continue
            yield _process_row(row, self.audio_key, self.text_key, self.target_sr)


class ASRSliceDataModule(LightningDataModule):
    def __init__(self, slice_cfg: Mapping[str, Any], ds_cfg: DatasetCFG, batch_size: int) -> None:
        super().__init__()
        self.slice_cfg = slice_cfg
        self.ds_cfg = ds_cfg
        self.batch_size = batch_size
        self.num_workers = (
            min(8, os.cpu_count() or 1)
            if ds_cfg.num_workers == -1
            else ds_cfg.num_workers
        )

    def setup(self, stage: str | None = None) -> None:
        streaming = bool(self.ds_cfg.streaming)
        dataset_cls = HFStreamingSliceDataset if streaming else HFSliceDataset
        self.dataset = dataset_cls(
            self.slice_cfg,
            self.ds_cfg.sample_rate,
            streaming=streaming,
        )

    def predict_dataloader(self) -> Any:
        lang = self.slice_cfg["lang_id"]
        num_workers = self.num_workers
        if self.ds_cfg.streaming and num_workers > 0:
            ds_obj = getattr(getattr(self, "dataset", None), "ds", None)
            num_shards = getattr(ds_obj, "num_shards", None) or getattr(ds_obj, "n_shards", None)
            if isinstance(num_shards, int) and num_shards > 0:
                num_workers = min(num_workers, num_shards)
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=self.ds_cfg.pin_memory,
            collate_fn=lambda batch: collate_asr_batch(batch, language=lang),
        )


def setup_datamodule(
    ds_cfg: DatasetCFG, batch_size: int
) -> dict[str, ASRSliceDataModule]:
    return {
        slice_name : ASRSliceDataModule(slice_cfg, ds_cfg, batch_size)
        for slice_name, slice_cfg in ds_cfg.hf_data_cfg.items()
    }