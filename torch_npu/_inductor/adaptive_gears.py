from __future__ import annotations

import copy
import logging
import math
import statistics
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

import torch


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass
class GearEventSample:
    """Single request event sample produced by shape handling, used as input for
    time-decayed window statistics (Section 5).

    Fields:
        event_ts: Event timestamp in seconds, used for time-decay weight w_t(e) = exp(-λ · Δt).
        raw_value: Original dimension value of the request, used for raw length distribution
            to generate addition candidates via median.
        pad_ratio: Padding ratio of this request, used for gear weighted average pad cost.
        split_ratio: Split ratio of this request, used for gear weighted average split cost.
    """

    event_ts: float
    raw_value: int
    pad_ratio: float
    split_ratio: float


@dataclass
class GearRuntimeState:
    """Per-gear runtime state storing decision data for eviction evaluation ("whether to evict"),
    not deletion safety ("whether safe to delete") which is handled by tree manager.

    Fields:
        gear_id: Unique gear identifier in the format "{shape_type}:{gear_value}".
        shape_type: Dimension type this gear belongs to (e.g. "batch_size", "seq_len").
        gear_value: The gear threshold value.
        samples: Windowed event sample list, supporting hit_rate, avg_pad, avg_split computation.
        created_ts: Gear creation timestamp, used for recent-use protection window.
        last_hit_ts: Timestamp of the most recent hit, used for recent-use protection window.
        delete_cooldown_until: Eviction cooldown deadline. Set when replacement loss exceeds
            threshold or max-gear protection triggers; the gear is excluded from eviction
            candidates during cooldown.
    """

    gear_id: str
    shape_type: str
    gear_value: int
    samples: List[GearEventSample] = field(default_factory=list)
    created_ts: float = 0.0
    last_hit_ts: float = 0.0
    delete_cooldown_until: Optional[float] = None


@dataclass
class GraphResourceHandle:
    """Registration record for a single graph resource, used for graph_count statistics
    and gear-graph association dedup. Graph cleanup (memory release, stream sync) is
    handled internally by NPUGraphTreeManager.remove_paths_by_shapes.

    Fields:
        graph_key: Unique graph identifier, used for dedup when multiple gears share the same graph.
        graph: Graph object reference, used to verify registration consistency.
        metadata: Additional metadata, e.g. composite_gear_graph marker.
        linked_gears: Set of associated gear_ids, used for cross-gear sharing tracking
            and graph_count dedup.
    """

    graph_key: str
    graph: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    linked_gears: Set[str] = field(default_factory=set)


@dataclass
class GraphCacheEntry:
    """All graph resources registered under a single gear, used for gear-to-graph mapping
    and active state management.

    Fields:
        gear_id: Owning gear's unique identifier.
        graph_resources: Registered graph resources keyed by graph_key.
        active: Whether this gear is active. Only active gears' graphs are counted in graph_count.
    """

    gear_id: str
    graph_resources: Dict[str, GraphResourceHandle] = field(default_factory=dict)
    active: bool = True


@dataclass
class GearSnapshot:
    """Snapshot of the current gear set, enabling lock-free reads from the request thread
    and computation on the worker thread based on a consistent view.

    Fields:
        active_gears: Current active gears, keyed by shape_type, values are gear value lists.
        handler_configs: Per-dimension shape handler configs, used to rebuild config on update commit.
        shape_handling: Associated NPUShapeHandling instance for accessing graph manager and runtime config.
    """

    active_gears: Dict[str, List[int]]
    handler_configs: List[Dict[str, Any]]
    shape_handling: Any

    def clone(self) -> "GearSnapshot":
        """Deep-copy the snapshot. active_gears and handler_configs are independent copies;
        shape_handling shares the reference."""
        return GearSnapshot(
            active_gears={shape_type: list(values) for shape_type, values in self.active_gears.items()},
            handler_configs=copy.deepcopy(self.handler_configs),
            shape_handling=self.shape_handling,
        )


@dataclass
class ScoreBreakdown:
    """Scoring result for a single gear, used for eviction ranking, replacement loss recording,
    and observability logging (Section 12.2).

    Fields:
        gear_id: Unique gear identifier.
        shape_type: Dimension type this gear belongs to.
        gear_value: The gear threshold value.
        hit_rate: Hit rate score component.
        avg_pad_ratio: Weighted average padding ratio component.
        avg_split_ratio: Weighted average split ratio component.
        score: Composite score = w_h * hit_rate - w_p * avg_pad - w_sp * avg_split.
        replace_loss: Replacement loss. Weighted average loss incurred when this gear's samples
            are remapped to the nearest remaining gear after deletion.
        replacement_gear_id: The best alternative gear_id identified during replacement loss computation.
    """

    gear_id: str
    shape_type: str
    gear_value: int
    hit_rate: float
    avg_pad_ratio: float
    avg_split_ratio: float
    score: float
    replace_loss: float = 0.0
    replacement_gear_id: Optional[str] = None


@dataclass
class GearUpdateContext:
    """Complete decision context for a single gear update round, constructed by the worker thread
    and consumed by the commit flow.

    Fields:
        stats_snapshot: Statistics snapshot, keyed by gear_id, values contain weighted_hits,
            avg_pad_ratio, avg_split_ratio, etc.
        candidate_evictions: Eviction candidates, keyed by shape_type, value is the lowest-score
            gear_id in that dimension.
        candidate_additions: Addition candidates, keyed by shape_type, value is the suggested
            new gear value.
        score_breakdowns: Scoring breakdown for all gears, keyed by gear_id.
        resource_budget: Resource budget info including device_memory_usage_ratio and graph_count.
    """

    stats_snapshot: Dict[str, Dict[str, Any]]
    candidate_evictions: Dict[str, str] = field(default_factory=dict)
    candidate_additions: Dict[str, int] = field(default_factory=dict)
    score_breakdowns: Dict[str, ScoreBreakdown] = field(default_factory=dict)
    resource_budget: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


class GearSnapshotStore:
    """Thread-safe store for the current gear snapshot.

    Provides lock-free reads via clone-on-read and atomic publishes via
    clone-on-write, ensuring the request thread never sees a partial update.
    """

    def __init__(self, initial_state: GearSnapshot) -> None:
        self._lock = threading.Lock()
        self._current_snapshot = initial_state.clone()

    def get_snapshot(self) -> GearSnapshot:
        with self._lock:
            return self._current_snapshot.clone()

    def publish_snapshot(self, snapshot: GearSnapshot) -> GearSnapshot:
        with self._lock:
            self._current_snapshot = snapshot.clone()
            return self._current_snapshot.clone()


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class GearScorer:
    """Scores gears based on time-decayed hit rate, padding cost, and split cost.

    Produces a ``ScoreBreakdown`` per gear used for eviction ranking, and computes
    replacement loss to decide whether a specific gear is safe to remove.
    """

    def __init__(self, adaptive_configs: Dict[str, float]) -> None:
        self.weight_hit = adaptive_configs.get("weight_hit", 0.60)
        self.weight_pad = adaptive_configs.get("weight_pad", 0.20)
        self.weight_split = adaptive_configs.get("weight_split", 0.20)

    def build_score_breakdown(
        self,
        snapshot: GearSnapshot,
        stats_snapshot: Dict[str, Dict],
        now_ts: float,
    ) -> Dict[str, ScoreBreakdown]:
        del now_ts
        totals_by_type: Dict[str, float] = {}
        for stat in stats_snapshot.values():
            totals_by_type.setdefault(stat["shape_type"], 0.0)
            totals_by_type[stat["shape_type"]] += stat["weighted_hits"]

        breakdowns: Dict[str, ScoreBreakdown] = {}
        for shape_type, gear_values in snapshot.active_gears.items():
            total_hits = max(totals_by_type.get(shape_type, 0.0), 1e-12)
            for gear_value in gear_values:
                gear_id = f"{shape_type}:{gear_value}"
                stat = stats_snapshot.get(gear_id)
                if stat is None:
                    hit_rate = 0.0
                    avg_pad_ratio = 0.0
                    avg_split_ratio = 0.0
                else:
                    hit_rate = stat["weighted_hits"] / total_hits
                    avg_pad_ratio = stat["avg_pad_ratio"]
                    avg_split_ratio = stat["avg_split_ratio"]
                score = (
                    self.weight_hit * hit_rate
                    - self.weight_pad * avg_pad_ratio
                    - self.weight_split * avg_split_ratio
                )
                breakdowns[gear_id] = ScoreBreakdown(
                    gear_id=gear_id,
                    shape_type=shape_type,
                    gear_value=gear_value,
                    hit_rate=hit_rate,
                    avg_pad_ratio=avg_pad_ratio,
                    avg_split_ratio=avg_split_ratio,
                    score=score,
                )
        return breakdowns

    def compute_replace_loss(
        self,
        snapshot: GearSnapshot,
        stats_snapshot: Dict[str, Dict],
        gear_id: str,
        now_ts: float,
    ) -> Tuple[float, Optional[str]]:
        del now_ts
        stat = stats_snapshot.get(gear_id)
        if stat is None:
            return 0.0, None

        shape_type = stat["shape_type"]
        gear_value = stat["gear_value"]
        alternatives = [
            candidate
            for candidate in snapshot.active_gears.get(shape_type, [])
            if candidate != gear_value
        ]
        if not alternatives:
            return float("inf"), None

        raw_samples = stat.get("raw_samples", [])
        if not raw_samples:
            replacement = min(alternatives, key=lambda candidate: abs(candidate - gear_value))
            return 0.0, f"{shape_type}:{replacement}"

        best_loss = float("inf")
        best_replacement = None
        for candidate in alternatives:
            total_loss = 0.0
            for raw_value in raw_samples:
                if candidate >= raw_value:
                    total_loss += (candidate - raw_value) / max(candidate, 1)
                else:
                    total_loss += (raw_value - candidate) / max(raw_value, 1)
            avg_loss = total_loss / max(len(raw_samples), 1)
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_replacement = candidate

        if best_replacement is None:
            return float("inf"), None
        return best_loss, f"{shape_type}:{best_replacement}"


# ---------------------------------------------------------------------------
# Graph Cache
# ---------------------------------------------------------------------------


class GraphCacheManager:
    """Manages gear-to-graph relationships and active graph counting.

    Graph cleanup (memory release, stream synchronization) is handled by
    NPUGraphTreeManager.remove_paths_by_shapes. This class only tracks
    registration, active state, and graph_count for resource budgeting.
    """

    def __init__(self) -> None:
        self._logger = logging.getLogger(__name__)
        self._lock = threading.RLock()
        self._entries: Dict[str, GraphCacheEntry] = {}
        self._graph_handles: Dict[str, GraphResourceHandle] = {}

    def sync_active_gears(self, active_gears: Dict[str, list[int]]) -> None:
        with self._lock:
            for shape_type, values in active_gears.items():
                for gear_value in values:
                    gear_id = f"{shape_type}:{gear_value}"
                    entry = self._ensure_entry(gear_id)
                    entry.active = True

    def retire_gears(self, gear_ids) -> None:
        with self._lock:
            retired = set(gear_ids)
            for gear_id in retired:
                entry = self._entries.get(gear_id)
                if entry is not None:
                    entry.active = False
            for gear_id in retired:
                entry = self._entries.get(gear_id)
                if entry is None:
                    continue
                for graph_key, handle in list(entry.graph_resources.items()):
                    handle.linked_gears.discard(gear_id)
                    if not handle.linked_gears:
                        self._graph_handles.pop(graph_key, None)
                entry.graph_resources.clear()
                self._drop_empty_entry(gear_id)

    def register_graph(
        self,
        gear_id: str,
        graph: Any,
        graph_key: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        with self._lock:
            entry = self._ensure_entry(gear_id)
            entry.active = True
            if graph_key is None:
                graph_key = f"graph_{len(entry.graph_resources)}"
            handle = self._graph_handles.get(graph_key)
            if handle is None:
                handle = GraphResourceHandle(
                    graph_key=graph_key,
                    graph=graph,
                    metadata=dict(metadata or {}),
                )
                self._graph_handles[graph_key] = handle
            else:
                if handle.graph is not None and handle.graph is not graph:
                    raise RuntimeError(
                        f"Graph resource already registered with different graph object: {graph_key}"
                    )
                if handle.graph is None:
                    handle.graph = graph
                if metadata:
                    handle.metadata.update(metadata)
            handle.linked_gears.add(gear_id)
            entry.graph_resources[graph_key] = handle
        return graph_key

    def unregister_graph(self, gear_id: str, graph_key: str) -> None:
        with self._lock:
            entry = self._entries.get(gear_id)
            if entry is None:
                return
            handle = entry.graph_resources.pop(graph_key, None)
            if handle is None:
                return
            handle.linked_gears.discard(gear_id)
            if not handle.linked_gears:
                self._graph_handles.pop(graph_key, None)
            self._drop_empty_entry(gear_id)

    def get_active_graph_count(self) -> int:
        with self._lock:
            active_graph_keys = {
                graph_key
                for graph_key, handle in self._graph_handles.items()
                if any(
                    self._entries.get(gid) is not None and self._entries[gid].active
                    for gid in handle.linked_gears
                )
            }
            return len(active_graph_keys)

    def _ensure_entry(self, gear_id: str) -> GraphCacheEntry:
        entry = self._entries.get(gear_id)
        if entry is None:
            entry = GraphCacheEntry(gear_id=gear_id)
            self._entries[gear_id] = entry
        return entry

    def _drop_empty_entry(self, gear_id: str) -> None:
        entry = self._entries.get(gear_id)
        if entry is None:
            return
        if entry.active or entry.graph_resources:
            return
        self._entries.pop(gear_id, None)


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------


class AdaptiveGearRuntime:
    """Central coordinator for the adaptive gear update mechanism.

    Manages the main request-path logic (event recording, snapshot reads, update
    triggering) and owns the worker thread pool, graph cache, scorer, and snapshot
    store. Graph cleanup after gear eviction is delegated to
    NPUGraphTreeManager.remove_paths_by_shapes via ``graph_path_cleanup_fn``.
    """

    DEFAULT_CONFIG = {
        "window_seconds": 300.0,
        "half_life_seconds": 150.0,
        "update_interval_seconds": 300.0,
        "pad_add_threshold": 0.35,
        "split_add_threshold": 0.20,
        "min_samples_per_gear": 5,
        "pad_add_min_samples": None,
        "split_add_min_samples": None,
        "min_gear_count_per_type": 1,
        "recent_use_protect_seconds": 300.0,
        "delete_cooldown_seconds": 60.0,
        "replace_loss_threshold": 0.60,
        "weight_hit": 0.60,
        "weight_pad": 0.20,
        "weight_split": 0.20,
        "graph_count_limit": None,
        "device_memory_usage_threshold_ratio": None,
        "worker_count": 1,
        "submit_wait_seconds": 0.05,
    }

    def __init__(
        self,
        shape_handling_configs: List[Dict[str, Any]],
        adaptive_configs: Dict[str, Any],
        shape_handling_builder: Callable[[List[Dict[str, Any]]], Any],
        graph_cache_manager: Optional[GraphCacheManager] = None,
        snapshot_store: Optional[GearSnapshotStore] = None,
        scorer: Optional[GearScorer] = None,
        graph_path_cleanup_fn: Optional[Callable[[List[Tuple[int, ...]]], None]] = None,
    ) -> None:
        self.shape_handling_builder = shape_handling_builder
        self.config = dict(self.DEFAULT_CONFIG)
        if adaptive_configs:
            self.config.update(adaptive_configs)
        if self.config.get("pad_add_min_samples") is None:
            self.config["pad_add_min_samples"] = self.config["min_samples_per_gear"]
        if self.config.get("split_add_min_samples") is None:
            self.config["split_add_min_samples"] = self.config["min_samples_per_gear"]

        self.graph_path_cleanup_fn = graph_path_cleanup_fn
        self.graph_cache_manager = graph_cache_manager or GraphCacheManager()
        self.scorer = scorer or GearScorer(self.config)
        self._sample_lock = threading.Lock()
        self._commit_lock = threading.Lock()
        self._queue_lock = threading.Lock()
        self._last_update_ts = 0.0
        self.pending_update_queue: Deque[float] = deque()
        self.worker_thread_pool = ThreadPoolExecutor(
            max_workers=max(int(self.config.get("worker_count", 1)), 1),
            thread_name_prefix="adaptive-gears",
        )
        self._update_future: Optional[Future] = None

        normalized_configs = self._normalize_configs(shape_handling_configs)
        self.config_by_type = {config["type"]: config for config in normalized_configs}
        initial_snapshot = self._build_snapshot(normalized_configs)
        self.snapshot_store = snapshot_store or GearSnapshotStore(initial_snapshot)
        self._states: Dict[str, GearRuntimeState] = {}
        self._ensure_runtime_states(initial_snapshot)
        self.graph_cache_manager.sync_active_gears(initial_snapshot.active_gears)

        self.worker = GearUpdateWorker(self)

    def get_active_shape_handling(self):
        return self.snapshot_store.get_snapshot().shape_handling

    def get_snapshot(self) -> GearSnapshot:
        return self.snapshot_store.get_snapshot()

    def wait_for_pending_updates(self, timeout: float = 1.0) -> None:
        deadline = time.time() + max(timeout, 0.0)
        while True:
            with self._queue_lock:
                future = self._update_future
                queue_empty = not self.pending_update_queue
            if future is None:
                return
            remaining = max(deadline - time.time(), 0.0)
            try:
                future.result(timeout=remaining)
            except TimeoutError:
                return
            with self._queue_lock:
                if queue_empty and (self._update_future is None or self._update_future.done()) and not self.pending_update_queue:
                    return

    def register_graph(
        self,
        gear_id: str,
        graph: Any,
        graph_key: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        return self.graph_cache_manager.register_graph(
            gear_id=gear_id,
            graph=graph,
            graph_key=graph_key,
            metadata=metadata,
        )

    def unregister_graph(self, gear_id: str, graph_key: str) -> None:
        self.graph_cache_manager.unregister_graph(gear_id, graph_key)

    def parse_gear_id(self, gear_id: str) -> Tuple[str, int]:
        shape_type, gear_value = gear_id.split(":", 1)
        return shape_type, int(gear_value)

    def record_event(
        self,
        snapshot: GearSnapshot,
        raw_shapes: List[Tuple[int, ...]],
        mapped_gear_shapes: List[Tuple[int, ...]],
        pad_ratios: List[float],
        split_ratios: List[float],
        event_ts: float,
    ) -> None:
        del snapshot
        if not raw_shapes or not mapped_gear_shapes:
            return
        raw_shape = raw_shapes[0]
        mapped_shape = mapped_gear_shapes[0]
        with self._sample_lock:
            for index, config in enumerate(self._ordered_configs()):
                raw_value = self._value_at(raw_shape, index)
                mapped_value = self._value_at(mapped_shape, index)
                if raw_value is None or mapped_value is None:
                    continue
                gear_id = f"{config['type']}:{mapped_value}"
                state = self._states.setdefault(
                    gear_id,
                    GearRuntimeState(
                        gear_id=gear_id,
                        shape_type=config["type"],
                        gear_value=mapped_value,
                    ),
                )
                sample = GearEventSample(
                    event_ts=event_ts,
                    raw_value=raw_value,
                    pad_ratio=float(self._value_at(pad_ratios, index, default=0.0) or 0.0),
                    split_ratio=float(self._value_at(split_ratios, index, default=0.0) or 0.0),
                )
                state.samples.append(sample)
                state.last_hit_ts = event_ts
                if len(state.samples) > 512:
                    state.samples = state.samples[-512:]

    def build_stats_snapshot(self, now_ts: float) -> Dict[str, Dict[str, Any]]:
        decay_lambda = math.log(2.0) / max(self.config["half_life_seconds"], 1e-6)
        window_seconds = self.config["window_seconds"]
        stats_snapshot: Dict[str, Dict[str, Any]] = {}
        with self._sample_lock:
            for gear_id, state in self._states.items():
                weighted_hits = 0.0
                weighted_pad_sum = 0.0
                weighted_split_sum = 0.0
                raw_samples = []
                kept_samples = []
                pad_sample_count = 0
                split_sample_count = 0
                for sample in state.samples:
                    age = now_ts - sample.event_ts
                    if age > window_seconds:
                        continue
                    weight = math.exp(-decay_lambda * max(age, 0.0))
                    weighted_hits += weight
                    weighted_pad_sum += sample.pad_ratio * weight
                    weighted_split_sum += sample.split_ratio * weight
                    raw_samples.append(sample.raw_value)
                    if sample.pad_ratio > 0.0:
                        pad_sample_count += 1
                    if sample.split_ratio > 0.0:
                        split_sample_count += 1
                    kept_samples.append(sample)
                state.samples = kept_samples
                avg_pad_ratio = weighted_pad_sum / max(weighted_hits, 1e-12)
                avg_split_ratio = weighted_split_sum / max(weighted_hits, 1e-12)
                stats_snapshot[gear_id] = {
                    "gear_id": gear_id,
                    "shape_type": state.shape_type,
                    "gear_value": state.gear_value,
                    "weighted_hits": weighted_hits,
                    "avg_pad_ratio": avg_pad_ratio,
                    "avg_split_ratio": avg_split_ratio,
                    "sample_count": len(raw_samples),
                    "pad_sample_count": pad_sample_count,
                    "split_sample_count": split_sample_count,
                    "raw_samples": raw_samples,
                    "created_ts": state.created_ts,
                    "last_hit_ts": state.last_hit_ts,
                    "delete_cooldown_until": state.delete_cooldown_until,
                }
        current_snapshot = self.get_snapshot()
        for shape_type, values in current_snapshot.active_gears.items():
            for gear_value in values:
                gear_id = f"{shape_type}:{gear_value}"
                stats_snapshot.setdefault(
                    gear_id,
                    {
                        "gear_id": gear_id,
                        "shape_type": shape_type,
                        "gear_value": gear_value,
                        "weighted_hits": 0.0,
                        "avg_pad_ratio": 0.0,
                        "avg_split_ratio": 0.0,
                        "sample_count": 0,
                        "pad_sample_count": 0,
                        "split_sample_count": 0,
                        "raw_samples": [],
                        "created_ts": 0.0,
                        "last_hit_ts": 0.0,
                        "delete_cooldown_until": None,
                    },
                )
        return stats_snapshot

    def maybe_trigger_update(self, event_ts: float) -> None:
        if not self._should_trigger_update(event_ts):
            return
        start_signal = None
        future = None
        with self._queue_lock:
            self.pending_update_queue.append(event_ts)
            if self._update_future is None or self._update_future.done():
                start_signal = threading.Event()
                self._update_future = self.worker_thread_pool.submit(self._drain_update_queue, start_signal)
            future = self._update_future
        if start_signal is not None:
            start_signal.wait(timeout=max(float(self.config.get("submit_wait_seconds", 0.0)), 0.0))
        if future is not None:
            try:
                future.result(timeout=max(float(self.config.get("submit_wait_seconds", 0.0)), 0.0))
            except TimeoutError:
                pass

    def mark_delete_cooldown(self, gear_id: str, now_ts: float) -> None:
        with self._sample_lock:
            state = self._states.get(gear_id)
            if state is not None:
                state.delete_cooldown_until = now_ts + self.config["delete_cooldown_seconds"]

    def commit_update(
        self,
        configs: List[Dict[str, Any]],
        removed_gears: List[str],
        now_ts: float = 0.0,
    ) -> Tuple[Optional[GearSnapshot], List[Tuple[int, ...]]]:
        next_snapshot = self._build_snapshot(configs)
        published_snapshot = self.snapshot_store.publish_snapshot(next_snapshot)
        self.graph_cache_manager.retire_gears(removed_gears)
        self.graph_cache_manager.sync_active_gears(published_snapshot.active_gears)
        self._ensure_runtime_states(published_snapshot, created_ts=now_ts)
        removed_shapes = self._compute_retired_shapes(removed_gears)
        return published_snapshot, removed_shapes

    def build_resource_budget(self) -> Dict[str, Any]:
        graph_count = self.graph_cache_manager.get_active_graph_count()
        graph_limit = self._normalize_limit(self.config.get("graph_count_limit"))
        device_memory_threshold = self._normalize_ratio(self.config.get("device_memory_usage_threshold_ratio"))
        device_memory_usage_ratio = self._get_device_memory_usage_ratio()
        return {
            "device_memory_usage_ratio": device_memory_usage_ratio,
            "device_memory_usage_threshold_ratio": device_memory_threshold,
            "graph_count": graph_count,
            "graph_count_limit": graph_limit,
            "device_memory_usage_high": (
                device_memory_threshold is not None
                and device_memory_usage_ratio is not None
                and device_memory_usage_ratio >= device_memory_threshold
            ),
            "graph_count_high": graph_limit is not None and graph_count >= graph_limit,
        }

    def is_max_gear_delete_safe(
        self,
        snapshot: GearSnapshot,
        stats_snapshot: Dict[str, Dict[str, Any]],
        gear_id: str,
    ) -> bool:
        stat = stats_snapshot.get(gear_id)
        if stat is None:
            return True
        shape_type = stat["shape_type"]
        gear_value = stat["gear_value"]
        active_gears = sorted(snapshot.active_gears.get(shape_type, []))
        if not active_gears or gear_value != active_gears[-1]:
            return True
        remaining_gears = [candidate for candidate in active_gears if candidate != gear_value]
        if not remaining_gears:
            return False
        next_max = remaining_gears[-1]
        for raw_value in stat.get("raw_samples", []):
            previous_splits = math.ceil(raw_value / max(gear_value, 1))
            next_splits = math.ceil(raw_value / max(next_max, 1))
            if next_splits > previous_splits:
                return False
        return True

    def is_resource_pressure_high(self, resource_budget: Dict[str, Any]) -> bool:
        return any(resource_budget.get(flag, False) for flag in ("device_memory_usage_high", "graph_count_high"))

    def _drain_update_queue(self, start_signal: Optional[threading.Event] = None) -> None:
        try:
            while True:
                with self._queue_lock:
                    if not self.pending_update_queue:
                        self._update_future = None
                        return
                    event_ts = self.pending_update_queue.pop()
                    self.pending_update_queue.clear()
                if start_signal is not None:
                    start_signal.set()
                    start_signal = None
                self.worker.run_once(event_ts)
                self._last_update_ts = max(self._last_update_ts, event_ts)
        finally:
            if start_signal is not None:
                start_signal.set()

    def _ordered_configs(self) -> List[Dict[str, Any]]:
        return [self.config_by_type[shape_type] for shape_type in sorted(self.config_by_type.keys())]

    def _normalize_configs(self, configs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        normalized = []
        for config in configs or []:
            normalized_config = copy.deepcopy(config)
            explicit_gears = bool(normalized_config.get("gears"))
            gears = normalized_config.get("gears") or self._expand_policy_gears(normalized_config)
            normalized_config["gears"] = sorted(set(int(gear) for gear in gears))
            if "min_size" not in normalized_config:
                normalized_config["min_size"] = min(normalized_config["gears"])
            if "max_size" not in normalized_config and not explicit_gears:
                normalized_config["max_size"] = max(normalized_config["gears"])
            normalized_config.setdefault("policy", "CUSTOM")
            normalized.append(normalized_config)
        return normalized

    def _expand_policy_gears(self, config: Dict[str, Any]) -> List[int]:
        min_size = int(config.get("min_size", 1))
        max_size = int(config.get("max_size", min_size))
        if max_size <= min_size:
            return [min_size]
        policy = config.get("policy", "TIMES")
        if policy != "TIMES":
            return [min_size, max_size]
        gears = [min_size]
        current = min_size
        while current < max_size:
            current *= 2
            if current < max_size:
                gears.append(current)
        if gears[-1] != max_size:
            gears.append(max_size)
        return gears

    def _build_snapshot(self, configs: List[Dict[str, Any]]) -> GearSnapshot:
        active_gears = {config["type"]: list(config.get("gears", [])) for config in configs}
        shape_handling = self.shape_handling_builder(copy.deepcopy(configs))
        return GearSnapshot(
            active_gears=active_gears,
            handler_configs=copy.deepcopy(configs),
            shape_handling=shape_handling,
        )

    def _ensure_runtime_states(self, snapshot: GearSnapshot, created_ts: float = 0.0) -> None:
        with self._sample_lock:
            for shape_type, gear_values in snapshot.active_gears.items():
                for gear_value in gear_values:
                    gear_id = f"{shape_type}:{gear_value}"
                    self._states.setdefault(
                        gear_id,
                        GearRuntimeState(
                            gear_id=gear_id,
                            shape_type=shape_type,
                            gear_value=gear_value,
                            created_ts=created_ts,
                        ),
                    )

    def _should_trigger_update(self, event_ts: float) -> bool:
        if event_ts - self._last_update_ts >= self.config["update_interval_seconds"]:
            return True
        resource_budget = self.build_resource_budget()
        return self.is_resource_pressure_high(resource_budget)

    def _compute_retired_shapes(self, gear_ids: List[str]) -> List[Tuple[int, ...]]:
        shapes: set[Tuple[int, ...]] = set()
        for gear_id in gear_ids:
            _, gear_value = self.parse_gear_id(gear_id)
            shapes.add((gear_value,))
        return list(shapes)

    def _normalize_limit(self, limit_value):
        if limit_value is None:
            return None
        try:
            normalized = int(limit_value)
        except (TypeError, ValueError):
            return None
        if normalized <= 0:
            return None
        return normalized

    def _normalize_ratio(self, ratio_value):
        if ratio_value is None:
            return None
        try:
            normalized = float(ratio_value)
        except (TypeError, ValueError):
            return None
        if normalized <= 0.0 or normalized > 1.0:
            return None
        return normalized

    def _get_device_memory_usage_ratio(self):
        try:
            free_bytes, total_bytes = torch.npu.mem_get_info()
        except Exception:
            return None
        if total_bytes <= 0:
            return None
        usage_ratio = 1.0 - (float(free_bytes) / float(total_bytes))
        return min(max(usage_ratio, 0.0), 1.0)

    def _value_at(self, values, index: int, default=None):
        if values is None:
            return default
        if isinstance(values, tuple):
            values = list(values)
        if isinstance(values, list):
            if index < len(values):
                return values[index]
            return default
        return default


# ---------------------------------------------------------------------------
# Update Worker
# ---------------------------------------------------------------------------


class GearUpdateWorker:
    """Asynchronous worker that executes gear update decisions.

    Runs inside the worker thread pool. ``run_once`` performs scoring, eviction
    candidate selection, addition candidate generation, and commit -- all under
    the commit lock. After the lock is released, calls ``graph_path_cleanup_fn``
    to safely clean up evicted gear paths via the tree manager.
    """

    def __init__(self, runtime: AdaptiveGearRuntime) -> None:
        self.runtime = runtime
        self.config = runtime.config
        self.scorer = runtime.scorer

    def run_once(self, now_ts: float):
        removed_shapes: List[Tuple[int, ...]] = []
        with self.runtime._commit_lock:
            snapshot = self.runtime.get_snapshot()
            stats_snapshot = self.runtime.build_stats_snapshot(now_ts)
            ctx = GearUpdateContext(
                stats_snapshot=stats_snapshot,
                resource_budget=self.runtime.build_resource_budget(),
            )
            ctx.score_breakdowns = self.scorer.build_score_breakdown(snapshot, stats_snapshot, now_ts)
            ctx.candidate_evictions = self.build_eviction_candidates(snapshot, stats_snapshot, now_ts)
            ctx.candidate_additions = self.build_addition_candidates(snapshot, stats_snapshot)
            result = self.commit_update(snapshot, ctx, now_ts)
            if result is not None:
                _, removed_shapes = result

        if removed_shapes and self.runtime.graph_path_cleanup_fn:
            self.runtime.graph_path_cleanup_fn(removed_shapes)
        return result

    def build_eviction_candidates(
        self,
        snapshot: GearSnapshot,
        stats_snapshot: Dict[str, Dict],
        now_ts: float,
    ) -> Dict[str, str]:
        breakdowns = self.scorer.build_score_breakdown(snapshot, stats_snapshot, now_ts)
        candidates_by_type: Dict[str, List[Tuple[float, str]]] = {}
        for gear_id, breakdown in breakdowns.items():
            stat = stats_snapshot.get(
                gear_id,
                {
                    "created_ts": 0.0,
                    "last_hit_ts": 0.0,
                    "delete_cooldown_until": None,
                },
            )
            if stat.get("delete_cooldown_until") and stat["delete_cooldown_until"] > now_ts:
                continue
            protect_anchor_ts = max(stat.get("created_ts", 0.0), stat.get("last_hit_ts", 0.0))
            if now_ts - protect_anchor_ts < self.config["recent_use_protect_seconds"]:
                continue
            if len(snapshot.active_gears.get(breakdown.shape_type, [])) <= self.config["min_gear_count_per_type"]:
                continue
            candidates_by_type.setdefault(breakdown.shape_type, []).append((breakdown.score, gear_id))
        selected_candidates = {}
        for shape_type, candidates in candidates_by_type.items():
            candidates.sort(key=lambda item: item[0])
            selected_candidates[shape_type] = candidates[0][1]
        return selected_candidates

    def build_addition_candidates(
        self,
        snapshot: GearSnapshot,
        stats_snapshot: Dict[str, Dict],
    ) -> Dict[str, int]:
        candidates_by_type: Dict[str, List[Tuple[Tuple[float, int], int]]] = {}
        for stat in stats_snapshot.values():
            enough_pad_samples = stat.get("pad_sample_count", 0) >= self.config["pad_add_min_samples"]
            enough_split_samples = stat.get("split_sample_count", 0) >= self.config["split_add_min_samples"]
            high_padding = stat["avg_pad_ratio"] >= self.config["pad_add_threshold"]
            high_split = stat["avg_split_ratio"] >= self.config["split_add_threshold"]
            if not ((enough_pad_samples and high_padding) or (enough_split_samples and high_split)):
                continue
            raw_samples = sorted(stat.get("raw_samples", []))
            if not raw_samples:
                continue
            candidate = int(statistics.median(raw_samples))
            shape_type = stat["shape_type"]
            active_gears = set(snapshot.active_gears.get(shape_type, []))
            lower_bound = self.runtime.config_by_type[shape_type].get("min_size", 1)
            upper_bound = self.runtime.config_by_type[shape_type].get("max_size", candidate)
            candidate = max(lower_bound, min(candidate, upper_bound))
            if candidate in active_gears:
                continue
            priority = self._build_addition_priority(stat)
            candidates_by_type.setdefault(shape_type, []).append((priority, candidate))
        selected_candidates = {}
        for shape_type, candidates in candidates_by_type.items():
            candidates.sort(key=lambda item: item[0], reverse=True)
            selected_candidates[shape_type] = candidates[0][1]
        return selected_candidates

    def commit_update(
        self,
        snapshot: GearSnapshot,
        ctx: GearUpdateContext,
        now_ts: float,
    ) -> Optional[Tuple[Optional[GearSnapshot], List[Tuple[int, ...]]]]:
        resource_pressure_high = self.runtime.is_resource_pressure_high(ctx.resource_budget)
        next_configs = copy.deepcopy(snapshot.handler_configs)
        next_active_gears = {
            shape_type: set(values)
            for shape_type, values in snapshot.active_gears.items()
        }
        removed_gears: List[str] = []
        added = False

        for shape_type, gear_id in ctx.candidate_evictions.items():
            shape_type, gear_value = self.runtime.parse_gear_id(gear_id)
            if len(next_active_gears.get(shape_type, set())) <= self.config["min_gear_count_per_type"]:
                continue
            replace_loss, replacement_gear_id = self.scorer.compute_replace_loss(
                snapshot,
                ctx.stats_snapshot,
                gear_id,
                now_ts,
            )
            breakdown = ctx.score_breakdowns.get(gear_id)
            if breakdown is not None:
                breakdown.replace_loss = replace_loss
                breakdown.replacement_gear_id = replacement_gear_id
            if replace_loss > self.config["replace_loss_threshold"]:
                self.runtime.mark_delete_cooldown(gear_id, now_ts)
                continue
            if not self.runtime.is_max_gear_delete_safe(snapshot, ctx.stats_snapshot, gear_id):
                self.runtime.mark_delete_cooldown(gear_id, now_ts)
                continue
            next_active_gears[shape_type].discard(gear_value)
            removed_gears.append(gear_id)

        addition_budget = None if not resource_pressure_high else len(removed_gears)
        for shape_type, candidate in ctx.candidate_additions.items():
            if addition_budget is not None and addition_budget <= 0:
                break
            if candidate in next_active_gears.setdefault(shape_type, set()):
                continue
            next_active_gears[shape_type].add(candidate)
            added = True
            if addition_budget is not None:
                addition_budget -= 1

        if not removed_gears and not added:
            return None

        for config in next_configs:
            active_values = sorted(next_active_gears.get(config["type"], set()))
            config["gears"] = active_values
            config["policy"] = "CUSTOM"

        return self.runtime.commit_update(next_configs, removed_gears, now_ts=now_ts)

    def _build_addition_priority(
        self,
        stat: Dict[str, object],
    ) -> Tuple[float, int]:
        pad_pressure = max(stat.get("avg_pad_ratio", 0.0) - self.config["pad_add_threshold"], 0.0)
        split_pressure = max(stat.get("avg_split_ratio", 0.0) - self.config["split_add_threshold"], 0.0)
        pressure = max(pad_pressure, split_pressure)
        sample_count_value = stat.get("sample_count", 0)
        sample_count = sample_count_value if isinstance(sample_count_value, int) else 0
        return (pressure, sample_count)


# ---------------------------------------------------------------------------
# Metadata collection utilities
# ---------------------------------------------------------------------------


def _resolve_dimension(config: Dict[str, Any], dimensions: List[int], position: int) -> int:
    if config.get("type") == "BATCHSIZE":
        if len(dimensions) == 0:
            return 0
        return dimensions[0]
    if len(dimensions) == 0:
        return 1
    if position < len(dimensions):
        return dimensions[position]
    return dimensions[0]


def _extract_gear_shape(tensors: List[torch.Tensor], configs: List[Dict[str, Any]]) -> List[Optional[int]]:
    gear_shape = []
    for config in configs:
        indices = config.get("indices", [])
        dimensions = config.get("dimensions", [])
        value = None
        target_indices = indices if len(indices) > 0 else list(range(len(tensors)))
        for position, tensor_index in enumerate(target_indices):
            if tensor_index >= len(tensors):
                continue
            tensor = tensors[tensor_index]
            dimension = _resolve_dimension(config, dimensions, position)
            if tensor.ndim > dimension:
                value = tensor.shape[dimension]
                break
        gear_shape.append(value)
    return gear_shape


def collect_transform_metadata(
    inputs: List[torch.Tensor],
    trans_outputs: List[List[torch.Tensor]],
    configs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    raw_shape = _extract_gear_shape(inputs, configs)
    metadata = []
    for output_group in trans_outputs:
        mapped_shape = _extract_gear_shape(output_group, configs)
        pad_ratios = []
        split_ratios = []
        for raw_value, mapped_value in zip(raw_shape, mapped_shape):
            if mapped_value is None:
                pad_ratios.append(0.0)
                split_ratios.append(0.0)
                continue
            if raw_value is None:
                raw_value = mapped_value
            pad_ratio = max(mapped_value - raw_value, 0) / max(mapped_value, 1)
            split_ratio = max(raw_value - mapped_value, 0) / max(raw_value, 1)
            pad_ratios.append(pad_ratio)
            split_ratios.append(split_ratio)
        metadata.append(
            {
                "raw_shapes": [tuple(raw_shape)],
                "mapped_shapes": [tuple(mapped_shape)],
                "pad_ratios": pad_ratios,
                "split_ratios": split_ratios,
            }
        )
    return metadata
