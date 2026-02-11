"""Streaming multi-dataset loader for MoE distillation training.

Supports weighted mixing of multiple HuggingFace datasets to match
SmolLM2's training distribution:
  60% FineWeb-Edu (educational web)
  25% DCLM-Edu (diverse web)
  10% Cosmopedia v2 (synthetic textbooks)
   5% FineMath (math reasoning)
"""

import torch
from torch.utils.data import IterableDataset
from typing import Optional, Iterator, Dict, List, Tuple
from transformers import AutoTokenizer
import random

STUDENT_MODEL = "HuggingFaceTB/SmolLM2-1.7B"

# SmolLM2 pretraining data mix (curated, all Apache 2.0 compatible)
DEFAULT_DATA_MIX: List[Tuple[str, str, float]] = [
    # (dataset_id, config_or_split, weight)
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 0.60),
    ("HuggingFaceTB/dclm-edu", "default", 0.25),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.10),
    ("HuggingFaceTB/finemath", "finemath-3plus", 0.05),
]


class StreamingTextDataset(IterableDataset):
    """Streams tokenized chunks from a single HuggingFace dataset.

    Tokenizes text on-the-fly and packs into fixed-length sequences.
    Compatible with DeepSpeed DataLoader (supports worker sharding).
    """

    def __init__(
        self,
        dataset_name: str = "DKYoon/SlimPajama-6B",
        dataset_config: str = None,
        split: str = "train",
        tokenizer_name: str = STUDENT_MODEL,
        seq_len: int = 2048,
        max_samples: Optional[int] = None,
    ):
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split
        self.seq_len = seq_len
        self.max_samples = max_samples

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _load_dataset(self):
        from datasets import load_dataset
        kwargs = dict(split=self.split, streaming=True)
        if self.dataset_config:
            return load_dataset(self.dataset_name, self.dataset_config, **kwargs)
        return load_dataset(self.dataset_name, **kwargs)

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        ds = self._load_dataset()

        buffer = []
        samples_yielded = 0

        for example in ds:
            if self.max_samples and samples_yielded >= self.max_samples:
                return

            # Handle different column names across datasets
            text = (example.get("text")
                    or example.get("content")
                    or example.get("code")
                    or "")
            if not text:
                continue

            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            buffer.extend(tokens)

            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[:self.seq_len + 1]
                buffer = buffer[self.seq_len + 1:]

                input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
                labels = torch.tensor(chunk[1:], dtype=torch.long)

                yield {"input_ids": input_ids, "labels": labels}
                samples_yielded += 1

                if self.max_samples and samples_yielded >= self.max_samples:
                    return


class MixedStreamingDataset(IterableDataset):
    """Weighted mix of multiple streaming datasets.

    At each sample, picks a dataset according to the weight distribution
    and yields the next chunk from that dataset's iterator.

    Usage:
        dataset = MixedStreamingDataset(
            data_mix=[
                ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 0.60),
                ("HuggingFaceTB/dclm-edu", "default", 0.25),
                ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.10),
                ("HuggingFaceTB/finemath", "finemath-3plus", 0.05),
            ],
            tokenizer_name="HuggingFaceTB/SmolLM2-1.7B",
        )
    """

    def __init__(
        self,
        data_mix: List[Tuple[str, str, float]] = None,
        tokenizer_name: str = STUDENT_MODEL,
        seq_len: int = 2048,
        max_samples: Optional[int] = None,
        seed: int = 42,
    ):
        self.data_mix = data_mix or DEFAULT_DATA_MIX
        self.tokenizer_name = tokenizer_name
        self.seq_len = seq_len
        self.max_samples = max_samples
        self.seed = seed

        # Normalize weights
        total_w = sum(w for _, _, w in self.data_mix)
        self.weights = [w / total_w for _, _, w in self.data_mix]
        self.dataset_ids = [(name, cfg) for name, cfg, _ in self.data_mix]

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        rng = random.Random(self.seed)

        # Worker sharding: each worker gets a different seed
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            rng = random.Random(self.seed + worker_info.id)

        # Create iterators for each dataset
        iters = []
        for name, cfg in self.dataset_ids:
            ds = StreamingTextDataset(
                dataset_name=name,
                dataset_config=cfg if cfg != "default" else None,
                tokenizer_name=self.tokenizer_name,
                seq_len=self.seq_len,
            )
            iters.append(iter(ds))

        samples_yielded = 0
        exhausted = set()

        while len(exhausted) < len(iters):
            if self.max_samples and samples_yielded >= self.max_samples:
                return

            # Pick dataset according to weights (skip exhausted ones)
            available = [(i, w) for i, w in enumerate(self.weights) if i not in exhausted]
            if not available:
                return

            total_w = sum(w for _, w in available)
            r = rng.random() * total_w
            cumulative = 0.0
            chosen = available[0][0]
            for idx, w in available:
                cumulative += w
                if r <= cumulative:
                    chosen = idx
                    break

            try:
                sample = next(iters[chosen])
                yield sample
                samples_yielded += 1
            except StopIteration:
                exhausted.add(chosen)

    def __repr__(self):
        parts = []
        for (name, cfg), w in zip(self.dataset_ids, self.weights):
            label = f"{name}/{cfg}" if cfg != "default" else name
            parts.append(f"  {w*100:5.1f}% {label}")
        return "MixedStreamingDataset(\n" + "\n".join(parts) + "\n)"


def get_train_dataset(
    tokenizer_name: str = STUDENT_MODEL,
    seq_len: int = 2048,
    max_samples: Optional[int] = None,
    single_dataset: Optional[str] = None,
    seed: int = 42,
) -> IterableDataset:
    """Get the training dataset.

    Args:
        single_dataset: If set, use this single dataset instead of the mix.
                        E.g. "DKYoon/SlimPajama-6B" for quick testing.
    """
    if single_dataset:
        return StreamingTextDataset(
            dataset_name=single_dataset,
            tokenizer_name=tokenizer_name,
            seq_len=seq_len,
            max_samples=max_samples,
        )

    return MixedStreamingDataset(
        tokenizer_name=tokenizer_name,
        seq_len=seq_len,
        max_samples=max_samples,
        seed=seed,
    )


def get_eval_dataset(
    tokenizer_name: str = STUDENT_MODEL,
    seq_len: int = 2048,
    n_samples: int = 200,
) -> list:
    """Get a fixed eval dataset (non-streaming) for perplexity evaluation.

    Uses FineWeb-Edu (main SmolLM2 data source), skipping first 100K
    examples to avoid overlap with training.
    """
    from datasets import load_dataset

    ds = load_dataset(
        "HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup",
        split="train", streaming=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Skip to avoid overlap with training
    ds = ds.skip(100_000)

    samples = []
    buffer = []
    for example in ds:
        if len(samples) >= n_samples:
            break
        text = example.get("text", "")
        if not text:
            continue
        tokens = tokenizer.encode(text, add_special_tokens=False)
        buffer.extend(tokens)
        while len(buffer) >= seq_len + 1 and len(samples) < n_samples:
            chunk = buffer[:seq_len + 1]
            buffer = buffer[seq_len + 1:]
            samples.append({
                "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                "labels": torch.tensor(chunk[1:], dtype=torch.long),
            })

    return samples
