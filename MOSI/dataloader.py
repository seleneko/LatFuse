from __future__ import annotations

import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PKL = os.path.join(os.path.dirname(HERE), "data", "MOSI", "aligned_50.pkl")

SPLITS = ("train", "valid", "test")
M = 3
N = 50

AV_MASK_MODES = ("text", "nonzero")
DEFAULT_AV_MASK = "nonzero"
TEXT, AUDIO, VISION = 0, 1, 2


def _scrub(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _av_valid_nonzero(feat: np.ndarray) -> np.ndarray:
    return np.abs(feat).sum(axis=-1) > 0


def load_mosi_pickle(path: str = DEFAULT_PKL) -> dict:

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(path, "rb") as f:
            return pickle.load(f)


def split_pickle_path(path: str | os.PathLike[str], split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    source = Path(path)
    return source.with_name(f"{source.stem}.{split}{source.suffix}")


def load_mosi_split(
    path: str = DEFAULT_PKL,
    split: str = "train",
    *,
    require_isolated: bool = True,
) -> dict:
    sidecar = split_pickle_path(path, split)
    if sidecar.is_file():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with sidecar.open("rb") as handle:
                value = pickle.load(handle)
        if isinstance(value, dict) and split in value and len(value) == 1:
            value = value[split]
        return value
    if require_isolated:
        raise FileNotFoundError(
            f"isolated MOSI split missing: {sidecar}; prepare split sidecars before "
            "starting search-mode training"
        )
    return load_mosi_pickle(path)[split]


class MOSIDataset(Dataset):

    def __init__(self, split_data: dict, av_mask: str = DEFAULT_AV_MASK) -> None:
        if av_mask not in AV_MASK_MODES:
            raise ValueError(f"av_mask must be one of {AV_MASK_MODES}, got {av_mask!r}")
        text = _scrub(split_data["text"])
        audio = _scrub(split_data["audio"])
        vision = _scrub(split_data["vision"])

        text_bert = np.asarray(split_data["text_bert"]).astype(np.int64)
        attn = text_bert[:, 1, :] > 0
        mask = np.repeat(attn[:, None, :], M, axis=1)
        if av_mask == "nonzero":
            mask[:, AUDIO, :] = _av_valid_nonzero(audio)
            mask[:, VISION, :] = _av_valid_nonzero(vision)
        self.av_mask = av_mask

        labels = np.asarray(split_data["regression_labels"], dtype=np.float32)

        self.text = torch.from_numpy(text)
        self.text_bert = torch.from_numpy(text_bert)
        self.audio = torch.from_numpy(audio)
        self.vision = torch.from_numpy(vision)
        self.mask = torch.from_numpy(mask)
        self.labels = torch.from_numpy(labels)
        self.ids = list(split_data["id"])

        assert self.text.shape[1] == N and self.mask.shape[1] == M
        assert self.text_bert.shape[1] == 3 and self.text_bert.dtype == torch.int64
        assert len(self.ids) == self.text.shape[0] == self.labels.shape[0]

    @classmethod
    def from_pickle(
        cls,
        path: str = DEFAULT_PKL,
        split: str = "train",
        av_mask: str = DEFAULT_AV_MASK,
        *,
        require_isolated: bool = True,
    ) -> "MOSIDataset":
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        return cls(
            load_mosi_split(path, split, require_isolated=require_isolated),
            av_mask=av_mask,
        )

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        return (
            self.text[i],
            self.text_bert[i],
            self.audio[i],
            self.vision[i],
            self.mask[i],
            self.labels[i],
            self.ids[i],
        )


def get_mosi_loaders(
    path: str = DEFAULT_PKL,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
    av_mask: str = DEFAULT_AV_MASK,
    splits: tuple[str, ...] = SPLITS,
    train_seed: int | None = None,
    require_isolated: bool | None = None,
):
    if not splits:
        raise ValueError("splits must not be empty")
    if len(set(splits)) != len(splits) or any(s not in SPLITS for s in splits):
        raise ValueError(f"splits must be unique entries from {SPLITS}, got {splits}")
    sidecars_available = all(
        split_pickle_path(path, split).is_file() for split in splits
    )
    if require_isolated is None:
        use_isolated = set(splits) != set(SPLITS) or sidecars_available
    else:
        use_isolated = require_isolated
    if use_isolated:
        datasets = {
            split: MOSIDataset(
                load_mosi_split(path, split, require_isolated=True), av_mask=av_mask
            )
            for split in splits
        }
    else:
        raw = load_mosi_pickle(path)
        datasets = {split: MOSIDataset(raw[split], av_mask=av_mask) for split in splits}
        del raw

    train_generator = None
    if "train" in splits and train_seed is not None:
        train_generator = torch.Generator()
        train_generator.manual_seed(train_seed)

    def _loader(split: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            datasets[split],
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=train_generator if shuffle else None,
        )

    return tuple(_loader(s, s == "train") for s in splits)
