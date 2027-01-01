"""Rule corpus management, canonical `.ugbc v2` cache, and live hot-swap Fuzzer feeder.

Provides:
  - `CanonicalRuleLibrary`: compiles and caches all 14 canonical games as stripped `.ugbc v2`.
  - `FuzzerCorpus`: compact on-disk (`manifest.json` + `.ugbc`) and in-memory verified synthetic corpus.
  - `RulePoolManager`: admission-gated (`verify_fuzz_safe`), checksum64-deduplicated, split-isolated
    (`train` vs `eval_holdout` vs canonical 14) rule generator and training-mix builder.
  - `LiveFuzzerFeeder`: sync or background-threaded continuous `train`-split generator calling
    `env.upsert_rule(pool_idx, compiled_rule, weight)` with retry logic and counters.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Optional

from fuzzer.generators import (
    FAMILIES,
    SPLIT_EVAL_HOLDOUT,
    SPLIT_TRAIN,
    VALID_SPLITS,
    synthesize_for_split,
)
from fuzzer.vm_bridge import (
    DEFAULT_UGBC_CACHE_DIR,
    CompiledGameRule,
    UniGameLib,
    compile_rule_spec,
    get_vm_lib,
    list_canonical_game_paths,
    load_ugbc_bytes,
)


@dataclass
class RuleEntry:
    """Metadata + compiled handle for a canonical or Fuzzer-synthesized rule."""

    name: str
    family: str
    split: str
    checksum64: int
    num_seats: int
    num_types: int
    total_cards: int
    compiled: CompiledGameRule
    ugbc_bytes: bytes
    seed_index: int = -1
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ugbc_size(self) -> int:
        return len(self.ugbc_bytes)


@dataclass
class GenerationStats:
    """Audit statistics for a corpus synthesis run."""

    attempted: int = 0
    compiled_ok: int = 0
    admitted: int = 0
    rejected_compile: int = 0
    rejected_fuzz_safe: int = 0
    rejected_duplicate: int = 0
    rejected_forbidden: int = 0
    elapsed_sec: float = 0.0
    total_ugbc_bytes: int = 0
    family_counts: dict[str, int] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        return (self.admitted / self.attempted) if self.attempted > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempted": self.attempted,
            "compiled_ok": self.compiled_ok,
            "admitted": self.admitted,
            "rejected_compile": self.rejected_compile,
            "rejected_fuzz_safe": self.rejected_fuzz_safe,
            "rejected_duplicate": self.rejected_duplicate,
            "rejected_forbidden": self.rejected_forbidden,
            "pass_rate": round(self.pass_rate, 6),
            "elapsed_sec": round(self.elapsed_sec, 4),
            "total_ugbc_bytes": self.total_ugbc_bytes,
            "family_counts": dict(self.family_counts),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenerationStats":
        return cls(
            attempted=int(data.get("attempted", 0)),
            compiled_ok=int(data.get("compiled_ok", 0)),
            admitted=int(data.get("admitted", 0)),
            rejected_compile=int(data.get("rejected_compile", 0)),
            rejected_fuzz_safe=int(data.get("rejected_fuzz_safe", 0)),
            rejected_duplicate=int(data.get("rejected_duplicate", 0)),
            rejected_forbidden=int(data.get("rejected_forbidden", 0)),
            elapsed_sec=float(data.get("elapsed_sec", 0.0)),
            total_ugbc_bytes=int(data.get("total_ugbc_bytes", 0)),
            family_counts={str(k): int(v) for k, v in data.get("family_counts", {}).items()},
        )


class CanonicalRuleLibrary:
    """Loads and disk-caches all 14 canonical `.ts` games as stripped `.ugbc v2` bytecode."""

    def __init__(
        self,
        *,
        cache_dir: Optional[str | Path] = None,
        bridge: Optional[UniGameLib] = None,
    ) -> None:
        self.bridge = bridge or get_vm_lib()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_UGBC_CACHE_DIR
        self._entries: dict[str, RuleEntry] = {}
        self._lock = threading.Lock()

    def _load_one(self, ts_path: Path, *, verify: bool = False) -> RuleEntry:
        name = ts_path.stem
        with self._lock:
            cached = self._entries.get(name)
            if cached is not None:
                return cached

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        ugbc_path = self.cache_dir / f"{name}.v2.stripped.ugbc"
        ts_mtime = ts_path.stat().st_mtime

        ugbc_bytes: Optional[bytes] = None
        if ugbc_path.is_file() and ugbc_path.stat().st_mtime >= ts_mtime:
            try:
                raw = ugbc_path.read_bytes()
                compiled = load_ugbc_bytes(raw, virtual_name=f"{name}.ugbc", bridge=self.bridge)
                ugbc_bytes = raw
            except Exception:
                ugbc_bytes = None

        if ugbc_bytes is None:
            r_ts = CompiledGameRule(ts_path, bridge=self.bridge)
            ugbc_bytes = r_ts.to_ugbc(strip_debug=True)
            tmp_path = ugbc_path.with_suffix(".ugbc.tmp")
            tmp_path.write_bytes(ugbc_bytes)
            tmp_path.replace(ugbc_path)
            compiled = load_ugbc_bytes(ugbc_bytes, virtual_name=f"{name}.ugbc", bridge=self.bridge)

        if verify and not compiled.verify_fuzz_safe(probe_episodes=8, max_actions_cap=4096):
            raise RuntimeError(f"Canonical game '{name}' failed verify_fuzz_safe")

        entry = RuleEntry(
            name=name,
            family="canonical",
            split="canonical",
            checksum64=compiled.checksum64,
            num_seats=compiled.num_seats,
            num_types=compiled.num_types,
            total_cards=compiled.total_cards,
            compiled=compiled,
            ugbc_bytes=ugbc_bytes,
            meta={"source_path": str(ts_path)},
        )
        with self._lock:
            self._entries[name] = entry
        return entry

    def load_all(self, *, verify: bool = False) -> list[CompiledGameRule]:
        """Loads all 14 canonical games as `.ugbc v2` and returns their `CompiledGameRule` handles."""
        return [e.compiled for e in self.entries(verify=verify)]

    def entries(self, *, verify: bool = False) -> list[RuleEntry]:
        """Returns all 14 canonical `RuleEntry` items in deterministic sorted order."""
        paths = list_canonical_game_paths()
        return [self._load_one(p, verify=verify) for p in paths]

    def get_entry(self, name: str, *, verify: bool = False) -> RuleEntry:
        """Loads a single canonical game by stem (e.g., `doudizhu_54`)."""
        for p in list_canonical_game_paths():
            if p.stem == name:
                return self._load_one(p, verify=verify)
        raise KeyError(f"Unknown canonical game '{name}'")

    def get(self, name: str, *, verify: bool = False) -> CompiledGameRule:
        return self.get_entry(name, verify=verify).compiled

    def get_many(self, names: Sequence[str], *, verify: bool = False) -> list[CompiledGameRule]:
        return [self.get(n, verify=verify) for n in names]

    def checksums(self) -> set[int]:
        return {e.checksum64 for e in self.entries()}


class FuzzerCorpus:
    """Verified synthetic rule corpus with compact `.ugbc v2` + `manifest.json` persistence."""

    MANIFEST_VERSION = 1

    def __init__(
        self,
        *,
        split: str,
        base_seed: int,
        entries: Sequence[RuleEntry],
        stats: Optional[GenerationStats] = None,
    ) -> None:
        self.split = str(split)
        self.base_seed = int(base_seed)
        self.entries: list[RuleEntry] = list(entries)
        self.stats = stats or GenerationStats(
            attempted=len(self.entries),
            compiled_ok=len(self.entries),
            admitted=len(self.entries),
            total_ugbc_bytes=sum(e.ugbc_size for e in self.entries),
            family_counts=dict(Counter(e.family for e in self.entries)),
        )

    def __len__(self) -> int:
        return len(self.entries)

    def compiled_rules(self) -> list[CompiledGameRule]:
        return [e.compiled for e in self.entries]

    def checksums(self) -> set[int]:
        return {e.checksum64 for e in self.entries}

    def summary(self) -> dict[str, Any]:
        family_dist = dict(sorted(Counter(e.family for e in self.entries).items()))
        seat_dist = dict(sorted(Counter(e.num_seats for e in self.entries).items()))
        card_counts = [e.total_cards for e in self.entries]
        card_bins = {
            "min": min(card_counts) if card_counts else 0,
            "max": max(card_counts) if card_counts else 0,
            "mean": round(sum(card_counts) / len(card_counts), 2) if card_counts else 0.0,
        }
        return {
            "split": self.split,
            "base_seed": self.base_seed,
            "count": len(self.entries),
            "unique_checksums": len(self.checksums()),
            "family_distribution": family_dist,
            "seat_distribution": seat_dist,
            "total_cards": card_bins,
            "total_ugbc_bytes": sum(e.ugbc_size for e in self.entries),
            "stats": self.stats.to_dict(),
        }

    def save(self, out_dir: str | Path) -> Path:
        """Writes `manifest.json` and one stripped `.ugbc` v2 file per rule into `out_dir`."""
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        # Clean stale `.ugbc` files in target dir if overwriting an existing corpus dir
        for stale in target.glob("*.ugbc"):
            stale.unlink()

        records: list[dict[str, Any]] = []
        for idx, entry in enumerate(self.entries):
            fname = f"{idx:04d}_{entry.family}_{entry.checksum64:016x}.ugbc"
            (target / fname).write_bytes(entry.ugbc_bytes)
            records.append(
                {
                    "file": fname,
                    "name": entry.name,
                    "family": entry.family,
                    "split": entry.split,
                    "seed_index": entry.seed_index,
                    "checksum64": entry.checksum64,
                    "checksum64_hex": f"{entry.checksum64:016x}",
                    "num_seats": entry.num_seats,
                    "num_types": entry.num_types,
                    "total_cards": entry.total_cards,
                    "ugbc_size": entry.ugbc_size,
                }
            )

        manifest = {
            "version": self.MANIFEST_VERSION,
            "split": self.split,
            "base_seed": self.base_seed,
            "count": len(records),
            "stats": self.stats.to_dict(),
            "rules": records,
        }
        manifest_path = target / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return manifest_path

    @classmethod
    def load(
        cls,
        corpus_dir: str | Path,
        *,
        bridge: Optional[UniGameLib] = None,
        verify: bool = False,
        probe_episodes: int = 8,
        max_actions_cap: int = 4096,
    ) -> "FuzzerCorpus":
        """Reloads a saved `.ugbc v2` corpus directory and verifies checksum64 integrity."""
        root = Path(corpus_dir)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Corpus manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        lib = bridge or get_vm_lib()

        entries: list[RuleEntry] = []
        for rec in manifest["rules"]:
            fpath = root / rec["file"]
            raw = fpath.read_bytes()
            compiled = load_ugbc_bytes(raw, virtual_name=rec["file"], bridge=lib)
            expected_ck = int(rec["checksum64"])
            if compiled.checksum64 != expected_ck:
                raise ValueError(
                    f"Checksum mismatch for {rec['file']}: manifest={expected_ck:016x}, "
                    f"loaded={compiled.checksum64:016x}"
                )
            if verify and not compiled.verify_fuzz_safe(
                probe_episodes=probe_episodes, max_actions_cap=max_actions_cap
            ):
                raise RuntimeError(f"Reloaded rule {rec['file']} failed verify_fuzz_safe")
            entries.append(
                RuleEntry(
                    name=str(rec["name"]),
                    family=str(rec["family"]),
                    split=str(rec["split"]),
                    checksum64=compiled.checksum64,
                    num_seats=compiled.num_seats,
                    num_types=compiled.num_types,
                    total_cards=compiled.total_cards,
                    compiled=compiled,
                    ugbc_bytes=raw,
                    seed_index=int(rec.get("seed_index", -1)),
                )
            )
        stats = GenerationStats.from_dict(manifest.get("stats", {}))
        return cls(
            split=str(manifest["split"]),
            base_seed=int(manifest.get("base_seed", 0)),
            entries=entries,
            stats=stats,
        )


class RulePoolManager:
    """Central manager coordinating the 14 canonical games and split-isolated Fuzzer corpora."""

    def __init__(
        self,
        *,
        bridge: Optional[UniGameLib] = None,
        cache_dir: Optional[str | Path] = None,
    ) -> None:
        self.bridge = bridge or get_vm_lib()
        self.canonical = CanonicalRuleLibrary(cache_dir=cache_dir, bridge=self.bridge)
        self._split_checksums: dict[str, set[int]] = {
            SPLIT_TRAIN: set(),
            SPLIT_EVAL_HOLDOUT: set(),
        }

    def register_checksums(self, split: str, checksums: Sequence[int] | set[int]) -> None:
        """Registers known checksums for a split so other splits automatically exclude them."""
        if split not in self._split_checksums:
            raise ValueError(f"Unknown split '{split}'; expected one of {VALID_SPLITS}")
        self._split_checksums[split].update(int(c) for c in checksums)

    def forbidden_checksums_for(
        self,
        split: str,
        *,
        extra_exclude: Optional[set[int]] = None,
    ) -> set[int]:
        """Returns checksums forbidden for `split`: all 14 canonical games + all other splits."""
        forbidden = set(self.canonical.checksums())
        for other_split, cks in self._split_checksums.items():
            if other_split != split:
                forbidden.update(cks)
        if extra_exclude:
            forbidden.update(extra_exclude)
        return forbidden

    def generate_corpus(
        self,
        count: int,
        *,
        split: str = SPLIT_TRAIN,
        base_seed: int = 20270101,
        families: Optional[Sequence[str]] = None,
        probe_episodes: int = 8,
        max_actions_cap: int = 4096,
        exclude_checksums: Optional[set[int]] = None,
        balanced: bool = True,
        max_attempts_factor: int = 12,
    ) -> FuzzerCorpus:
        """Synthesizes `count` unique, admission-verified rules for `split` with strict zero overlap."""
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split '{split}'; expected one of {VALID_SPLITS}")
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}")

        fam_list = tuple(FAMILIES if families is None else families)
        if not fam_list:
            raise ValueError("families must be non-empty")
        for f in fam_list:
            if f not in FAMILIES:
                raise ValueError(f"Unknown family '{f}'; expected subset of {FAMILIES}")

        forbidden = self.forbidden_checksums_for(split, extra_exclude=exclude_checksums)
        seen: set[int] = set()
        entries: list[RuleEntry] = []
        stats = GenerationStats()
        t0 = time.perf_counter()

        max_attempts = max(count * max_attempts_factor, count + 64)
        seed_idx = 0
        # Target per-family quotas when balanced=True so all 4 families stay evenly distributed
        quotas: dict[str, int] = {}
        if balanced and count > 0:
            base_q, rem_q = divmod(count, len(fam_list))
            for i, f in enumerate(fam_list):
                quotas[f] = base_q + (1 if i < rem_q else 0)
        fam_admitted: Counter[str] = Counter()

        while len(entries) < count and stats.attempted < max_attempts:
            if balanced:
                pending_fams = [f for f in fam_list if fam_admitted[f] < quotas[f]]
                req_family = pending_fams[stats.attempted % len(pending_fams)]
            else:
                req_family = fam_list[stats.attempted % len(fam_list)]

            stats.attempted += 1
            cur_idx = seed_idx
            seed_idx += 1

            fam_name, spec = synthesize_for_split(
                split,
                cur_idx,
                base_seed=base_seed,
                family=req_family,
            )
            try:
                compiled_raw = compile_rule_spec(
                    spec,
                    virtual_name=f"{split}_{fam_name}_{cur_idx}.json",
                    bridge=self.bridge,
                )
                stats.compiled_ok += 1
            except Exception:
                stats.rejected_compile += 1
                continue

            ck = compiled_raw.checksum64
            if ck in forbidden:
                stats.rejected_forbidden += 1
                continue
            if ck in seen:
                stats.rejected_duplicate += 1
                continue

            if not compiled_raw.verify_fuzz_safe(
                probe_episodes=probe_episodes,
                max_actions_cap=max_actions_cap,
            ):
                stats.rejected_fuzz_safe += 1
                continue

            ugbc = compiled_raw.to_ugbc(strip_debug=True)
            compiled_bin = load_ugbc_bytes(
                ugbc,
                virtual_name=f"{split}_{fam_name}_{ck:016x}.ugbc",
                bridge=self.bridge,
            )
            seen.add(ck)
            fam_admitted[fam_name] += 1
            stats.admitted += 1
            stats.total_ugbc_bytes += len(ugbc)

            entries.append(
                RuleEntry(
                    name=str(spec.get("title", f"{fam_name}_{cur_idx}")),
                    family=fam_name,
                    split=split,
                    checksum64=ck,
                    num_seats=compiled_bin.num_seats,
                    num_types=compiled_bin.num_types,
                    total_cards=compiled_bin.total_cards,
                    compiled=compiled_bin,
                    ugbc_bytes=ugbc,
                    seed_index=cur_idx,
                )
            )

        stats.elapsed_sec = time.perf_counter() - t0
        stats.family_counts = dict(sorted(fam_admitted.items()))

        if len(entries) < count:
            raise RuntimeError(
                f"Could only admit {len(entries)}/{count} rules for split='{split}' after "
                f"{stats.attempted} attempts (stats={stats.to_dict()})"
            )

        self.register_checksums(split, seen)
        return FuzzerCorpus(split=split, base_seed=base_seed, entries=entries, stats=stats)

    def build_training_mix(
        self,
        *,
        canonical_names: Optional[Sequence[str]] = None,
        fuzzer_corpus: Optional[FuzzerCorpus] = None,
        fuzzer_ratio: float = 0.4,
    ) -> tuple[list[CompiledGameRule], list[float], list[RuleEntry]]:
        """Builds `(rules, weights, entries)` combining canonical games and Fuzzer rules at `fuzzer_ratio`."""
        if canonical_names is None:
            canon_entries = self.canonical.entries()
        else:
            canon_entries = [self.canonical.get_entry(n) for n in canonical_names]

        fuzz_entries = list(fuzzer_corpus.entries) if fuzzer_corpus is not None else []
        if not canon_entries and not fuzz_entries:
            raise ValueError("build_training_mix requires at least one canonical or fuzzer rule")

        entries: list[RuleEntry] = []
        weights: list[float] = []
        if canon_entries and fuzz_entries:
            r = max(0.0, min(1.0, float(fuzzer_ratio)))
            c_w = (1.0 - r) / len(canon_entries)
            f_w = r / len(fuzz_entries)
            entries.extend(canon_entries)
            weights.extend([c_w] * len(canon_entries))
            entries.extend(fuzz_entries)
            weights.extend([f_w] * len(fuzz_entries))
        elif canon_entries:
            entries.extend(canon_entries)
            weights.extend([1.0 / len(canon_entries)] * len(canon_entries))
        else:
            entries.extend(fuzz_entries)
            weights.extend([1.0 / len(fuzz_entries)] * len(fuzz_entries))

        return [e.compiled for e in entries], weights, entries


class LiveFuzzerFeeder:
    """Continuous `train`-split Fuzzer generator supporting synchronous and background-threaded
    hot-swapping into `MultiRuleVectorizedEnv` / `AsyncDoubleBufferedEnv` via `upsert_rule()`."""

    def __init__(
        self,
        *,
        base_seed: int = 20270999,
        families: Optional[Sequence[str]] = None,
        probe_episodes: int = 8,
        max_actions_cap: int = 4096,
        exclude_checksums: Optional[set[int]] = None,
        buffer_size: int = 8,
        max_retries: int = 32,
        bridge: Optional[UniGameLib] = None,
    ) -> None:
        self.bridge = bridge or get_vm_lib()
        self.base_seed = int(base_seed)
        self.families = tuple(FAMILIES if families is None else families)
        self.probe_episodes = int(probe_episodes)
        self.max_actions_cap = int(max_actions_cap)
        self.buffer_size = max(1, int(buffer_size))
        self.max_retries = max(1, int(max_retries))
        self._exclude: set[int] = set(exclude_checksums or ())
        self._seen: set[int] = set()

        self._lock = threading.Lock()
        self._seed_cursor = 0
        self.generated = 0
        self.admitted = 0
        self.rejected = 0
        self.swapped = 0

        self._queue: queue.Queue[RuleEntry] = queue.Queue(maxsize=self.buffer_size)
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _next_candidate_index(self) -> tuple[int, str]:
        with self._lock:
            idx = self._seed_cursor
            self._seed_cursor += 1
        fam = self.families[idx % len(self.families)]
        return idx, fam

    def _synthesize_one_verified(self) -> Optional[RuleEntry]:
        for _ in range(self.max_retries):
            if self._stop_evt.is_set():
                return None
            idx, req_fam = self._next_candidate_index()
            with self._lock:
                self.generated += 1

            fam_name, spec = synthesize_for_split(
                SPLIT_TRAIN,
                idx,
                base_seed=self.base_seed,
                family=req_fam,
            )
            try:
                compiled_raw = compile_rule_spec(
                    spec,
                    virtual_name=f"live_{fam_name}_{idx}.json",
                    bridge=self.bridge,
                )
            except Exception:
                with self._lock:
                    self.rejected += 1
                continue

            ck = compiled_raw.checksum64
            with self._lock:
                is_dup = ck in self._exclude or ck in self._seen
            if is_dup:
                with self._lock:
                    self.rejected += 1
                continue

            if not compiled_raw.verify_fuzz_safe(
                probe_episodes=self.probe_episodes,
                max_actions_cap=self.max_actions_cap,
            ):
                with self._lock:
                    self.rejected += 1
                continue

            ugbc = compiled_raw.to_ugbc(strip_debug=True)
            compiled_bin = load_ugbc_bytes(
                ugbc,
                virtual_name=f"live_{fam_name}_{ck:016x}.ugbc",
                bridge=self.bridge,
            )
            with self._lock:
                self._seen.add(ck)
                self.admitted += 1

            return RuleEntry(
                name=str(spec.get("title", f"live_{fam_name}_{idx}")),
                family=fam_name,
                split=SPLIT_TRAIN,
                checksum64=ck,
                num_seats=compiled_bin.num_seats,
                num_types=compiled_bin.num_types,
                total_cards=compiled_bin.total_cards,
                compiled=compiled_bin,
                ugbc_bytes=ugbc,
                seed_index=idx,
            )
        return None

    def _worker_loop(self) -> None:
        while not self._stop_evt.is_set():
            entry = self._synthesize_one_verified()
            if entry is None:
                time.sleep(0.01)
                continue
            while not self._stop_evt.is_set():
                try:
                    self._queue.put(entry, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def start(self) -> "LiveFuzzerFeeder":
        """Starts the low-priority daemon background producer thread."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="UniGameLiveFuzzerFeeder",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self, *, timeout: float = 2.0) -> None:
        """Stops the background producer thread cleanly."""
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def next_rule(self, *, timeout: float = 0.0) -> RuleEntry:
        """Returns a verified `RuleEntry` from the background queue, or synthesizes synchronously."""
        try:
            if timeout > 0.0:
                return self._queue.get(timeout=timeout)
            return self._queue.get_nowait()
        except queue.Empty:
            entry = self._synthesize_one_verified()
            if entry is None:
                raise RuntimeError(
                    f"LiveFuzzerFeeder failed to synthesize a verified rule within {self.max_retries} retries"
                )
            return entry

    def swap_once(
        self,
        env: Any,
        pool_idx: int,
        weight: float = 1.0,
        *,
        timeout: float = 0.0,
    ) -> RuleEntry:
        """Hot-swaps a newly verified `train`-split rule into `env` via `env.upsert_rule()`."""
        entry = self.next_rule(timeout=timeout)
        env.upsert_rule(int(pool_idx), entry.compiled, float(weight))
        with self._lock:
            self.swapped += 1
        return entry

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "generated": self.generated,
                "admitted": self.admitted,
                "rejected": self.rejected,
                "swapped": self.swapped,
                "queued": self._queue.qsize(),
            }

    def __enter__(self) -> "LiveFuzzerFeeder":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


__all__ = [
    "RuleEntry",
    "GenerationStats",
    "CanonicalRuleLibrary",
    "FuzzerCorpus",
    "RulePoolManager",
    "LiveFuzzerFeeder",
]
