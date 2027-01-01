"""Offline & human trajectory recorder and replay dataset (`10%` replay mixing + Stage-1 warm-up).

Format on disk:
  - `shard_000000.pt`, `shard_000001.pt`, ...: lists of Zero Game-ID `TransitionRecord.to_tensor_dict()`
  - `index.jsonl`: one JSON line per shard with summary stats (`file`, `num_samples`, `mean_obs_len`,
    `learner_ratio`, `created_ts`).

Graceful degradation:
  - If `dir` is `None`, missing, or contains no shards, `OfflineReplayDataset` reports `len == 0`
    and `effective_mix_ratio == 0.0` without raising any exception.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any, Optional, Sequence

import torch

from train.trajectory import TransitionRecord, collate_transitions


class TrajectoryRecorder:
    """Writes Zero Game-ID `TransitionRecord` shards to `.pt` + `index.jsonl`."""

    FORMAT_VERSION: int = 1

    def __init__(
        self,
        out_dir: str | Path,
        *,
        shard_size: int = 512,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = max(1, int(shard_size))
        self.index_path = self.out_dir / "index.jsonl"
        self._buffer: list[TransitionRecord] = []
        self._next_shard_idx = self._discover_next_shard_idx()
        self.total_written: int = 0
        self.shards_written: int = 0

    def _discover_next_shard_idx(self) -> int:
        existing = sorted(self.out_dir.glob("shard_*.pt"))
        if not existing:
            return 0
        last = existing[-1].stem.replace("shard_", "")
        try:
            return int(last) + 1
        except ValueError:
            return len(existing)

    def add(self, records: Sequence[TransitionRecord]) -> int:
        """Buffers `records` and flushes full shards automatically. Returns newly flushed count."""
        flushed = 0
        for rec in records:
            self._buffer.append(rec)
            if len(self._buffer) >= self.shard_size:
                flushed += self.flush()
        return flushed

    def flush(self) -> int:
        """Writes all buffered records to a new `.pt` shard and appends to `index.jsonl`."""
        if not self._buffer:
            return 0
        n = len(self._buffer)
        fname = f"shard_{self._next_shard_idx:06d}.pt"
        shard_path = self.out_dir / fname
        tmp_path = self.out_dir / f".{fname}.tmp"

        payload = {
            "format_version": self.FORMAT_VERSION,
            "num_samples": n,
            "records": [r.to_tensor_dict() for r in self._buffer],
        }
        torch.save(payload, tmp_path)
        tmp_path.replace(shard_path)

        mean_obs_len = sum(r.obs_len for r in self._buffer) / float(n)
        learner_ratio = sum(1 for r in self._buffer if r.is_learner) / float(n)
        term_count = sum(1 for r in self._buffer if r.terminal_flag != 0)
        meta = {
            "format_version": self.FORMAT_VERSION,
            "file": fname,
            "num_samples": n,
            "mean_obs_len": round(mean_obs_len, 2),
            "learner_ratio": round(learner_ratio, 4),
            "terminal_samples": term_count,
            "created_ts": round(time.time(), 3),
        }
        with self.index_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta, ensure_ascii=False) + "\n")

        self._buffer.clear()
        self._next_shard_idx += 1
        self.total_written += n
        self.shards_written += 1
        return n

    def close(self) -> int:
        return self.flush()

    def __enter__(self) -> "TrajectoryRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class OfflineReplayDataset:
    """Loads recorded offline `.pt` shards + `index.jsonl` for Stage-1 pretraining and online mixing."""

    def __init__(
        self,
        replay_dir: Optional[str | Path] = None,
        *,
        max_cached_samples: int = 8192,
        seed: int = 20270101,
    ) -> None:
        self.replay_dir = Path(replay_dir) if replay_dir else None
        self.max_cached_samples = max(1, int(max_cached_samples))
        self._rng = random.Random(int(seed))
        self.shard_paths: list[Path] = []
        self.records: list[TransitionRecord] = []
        self.index_meta: list[dict[str, Any]] = []

        if self.replay_dir is not None and self.replay_dir.is_dir():
            self._load_directory(self.replay_dir)

    def _load_directory(self, root: Path) -> None:
        index_path = root / "index.jsonl"
        shard_files: list[Path] = []
        if index_path.is_file():
            for line in index_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    meta = json.loads(line)
                except json.JSONDecodeError:
                    continue
                fname = meta.get("file")
                if not fname:
                    continue
                p = root / str(fname)
                if p.is_file():
                    self.index_meta.append(meta)
                    shard_files.append(p)
        else:
            shard_files = sorted(root.glob("shard_*.pt"))

        self.shard_paths = shard_files
        loaded: list[TransitionRecord] = []
        for sp in shard_files:
            try:
                raw = torch.load(sp, map_location="cpu", weights_only=False)
            except Exception:
                continue
            raw_recs = raw.get("records", []) if isinstance(raw, dict) else []
            for item in raw_recs:
                loaded.append(TransitionRecord.from_tensor_dict(item))
                if len(loaded) >= self.max_cached_samples:
                    break
            if len(loaded) >= self.max_cached_samples:
                break
        self.records = loaded

    def __len__(self) -> int:
        return len(self.records)

    @property
    def is_empty(self) -> bool:
        return len(self.records) == 0

    def sample_records(
        self,
        n: int,
        rng: Optional[random.Random] = None,
    ) -> list[TransitionRecord]:
        total = len(self.records)
        if total == 0 or n <= 0:
            return []
        r = rng if rng is not None else self._rng
        if total >= n:
            idxs = r.sample(range(total), n)
        else:
            idxs = [r.randrange(total) for _ in range(n)]
        return [self.records[idx] for idx in idxs]

    def sample_batch(
        self,
        batch_size: int,
        *,
        rng: Optional[random.Random] = None,
        device: Optional[torch.device] = None,
    ) -> Optional[dict[str, torch.Tensor]]:
        recs = self.sample_records(batch_size, rng=rng)
        if not recs:
            return None
        return collate_transitions(recs, device=device)

    def summary(self) -> dict[str, Any]:
        return {
            "dir": str(self.replay_dir) if self.replay_dir is not None else None,
            "num_shards": len(self.shard_paths),
            "num_loaded_samples": len(self.records),
            "is_empty": self.is_empty,
        }


__all__ = [
    "TrajectoryRecorder",
    "OfflineReplayDataset",
]
