"""Retraction impact-scope planning and strategy adjudication.

The ledger supports three retraction executions:

* ``snapshot`` -- O(1) restore of the parent checkpoint of the latest native
  batch. Exact when retracting the last committed batch whose checkpoint is the
  current active head (the historical late-retraction contract).
* ``recompute`` -- stream every still-valid batch's persisted replay source in
  commit order and re-run alignment / gradient steps / exact reduction, so the
  surviving shifts keep a trajectory consistent with their own data and the
  ledger loses only the retracted portion. Cost scales with the surviving data.
* ``cascade`` -- set-based invalidation of the whole affected suffix plus an
  O(1) predecessor snapshot restore. Fast and memory-bounded, but it also voids
  unaffected normal shifts that happen to sit downstream.

``auto`` adjudicates from the batch's impact scope: the cheap exact snapshot
path when applicable, precise recompute while the replay scope is inside the
configured budget, otherwise the bounded cascade path.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from typing import Callable

from biomass_tar_calor.catalyst_step_acc.contracts import CalorificModelState
from biomass_tar_calor.gasifier_ckpt_db.contracts import (
    RETRACTION_STRATEGY_AUTO,
    RETRACTION_STRATEGY_CASCADE,
    RETRACTION_STRATEGY_RECOMPUTE,
    RETRACTION_STRATEGY_SNAPSHOT,
    RETRACTION_STRATEGIES,
    BatchReplaySource,
    RebuiltCheckpoint,
    RetractionDecision,
    RetractionImpactScope,
    RetractionPolicy,
)

# A committed-chain row as returned by the ledger: (batch_key, version, lot_keys_json).
ChainRow = tuple[str, int, str]

RebuildExecutor = Callable[
    [Iterable[BatchReplaySource], CalorificModelState],
    RebuiltCheckpoint,
]


def lot_key_count(lot_keys_json: str) -> int:
    try:
        value = json.loads(lot_keys_json)
    except (TypeError, ValueError):
        return 0
    return len(value) if isinstance(value, (list, tuple)) else 0


def build_retraction_scope(
    target_batch_keys: Sequence[str],
    target_versions: Sequence[int],
    chain_rows: Sequence[ChainRow],
) -> RetractionImpactScope:
    """Compute the impact radius and replay cost over the committed chain."""
    targets = tuple(target_batch_keys)
    target_set = set(targets)
    positions = {key: idx for idx, (key, _version, _lots) in enumerate(chain_rows)}
    missing = [key for key in targets if key not in positions]
    if missing:
        raise ValueError(f"Batch key(s) not present in committed chain: {missing}")

    target_positions = sorted(positions[key] for key in targets)
    first_affected_pos = target_positions[0]

    affected = tuple(key for key, _v, _lots in chain_rows[first_affected_pos:])
    downstream = tuple(key for key in affected if key not in target_set)
    surviving = tuple(key for key, _v, _lots in chain_rows if key not in target_set)

    lot_counts = {key: lot_key_count(lots_json) for key, _v, lots_json in chain_rows}
    downstream_lots = sum(lot_counts[key] for key in downstream)
    surviving_lots = sum(lot_counts[key] for key in surviving)

    return RetractionImpactScope(
        target_batch_keys=targets,
        target_versions=tuple(int(v) for v in target_versions),
        committed_batch_count=len(chain_rows),
        affected_batch_keys=affected,
        downstream_batch_keys=downstream,
        downstream_lot_count=downstream_lots,
        surviving_batch_keys=surviving,
        surviving_batch_count=len(surviving),
        surviving_lot_count=surviving_lots,
    )


def decide_retraction_strategy(
    *,
    requested_strategy: str | None,
    policy: RetractionPolicy | None,
    scope: RetractionImpactScope,
    snapshot_eligible: bool,
    all_sources_available: bool,
) -> RetractionDecision:
    """Choose (or validate an explicit) retraction strategy for the scope."""
    effective_policy = policy or RetractionPolicy()
    requested = (requested_strategy or effective_policy.strategy or RETRACTION_STRATEGY_AUTO).strip().lower()
    if requested not in RETRACTION_STRATEGIES:
        raise ValueError(
            f"Unknown retraction strategy '{requested_strategy}'; "
            f"expected one of {', '.join(RETRACTION_STRATEGIES)}"
        )

    if requested == RETRACTION_STRATEGY_SNAPSHOT:
        if not snapshot_eligible:
            raise ValueError(
                "snapshot retraction is only exact for the latest committed batch "
                "whose native checkpoint is the current active head; use 'recompute' "
                "or 'cascade' for a batch with downstream history"
            )
        return RetractionDecision(
            RETRACTION_STRATEGY_SNAPSHOT, scope,
            "target is the latest committed batch on the active native head; "
            "parent snapshot is the exact surviving ledger and model trajectory",
        )

    if requested == RETRACTION_STRATEGY_CASCADE:
        return RetractionDecision(
            RETRACTION_STRATEGY_CASCADE, scope,
            f"operator requested cascade void of {len(scope.affected_batch_keys)} "
            f"affected batch(es) ({len(scope.downstream_batch_keys)} downstream normal shift(s))",
        )

    if requested == RETRACTION_STRATEGY_RECOMPUTE:
        if not all_sources_available:
            raise ValueError(
                "recompute retraction requires persisted batch replay sources for every "
                "surviving batch; commits through GasifierCalorPipeline persist them"
            )
        return RetractionDecision(
            RETRACTION_STRATEGY_RECOMPUTE, scope,
            f"operator requested exact replay of {scope.surviving_batch_count} surviving "
            f"batch(es) / {scope.surviving_lot_count} lot(s)",
        )

    # AUTO adjudication driven by the batch's impact scope.
    if snapshot_eligible:
        return RetractionDecision(
            RETRACTION_STRATEGY_SNAPSHOT, scope,
            "no downstream impact and target is the active native head; O(1) parent snapshot is exact",
        )

    within_budget = (
        all_sources_available
        and scope.surviving_lot_count <= effective_policy.max_recompute_lots
        and scope.surviving_batch_count <= effective_policy.max_recompute_batches
    )
    if within_budget:
        return RetractionDecision(
            RETRACTION_STRATEGY_RECOMPUTE, scope,
            f"impact scope is bounded (replay {scope.surviving_batch_count} batch(es) / "
            f"{scope.surviving_lot_count} lot(s) within budget "
            f"{effective_policy.max_recompute_batches} batches / {effective_policy.max_recompute_lots} lots); "
            "precise rebuild preserves unaffected later shifts",
        )

    if not all_sources_available:
        return RetractionDecision(
            RETRACTION_STRATEGY_CASCADE, scope,
            "surviving replay sources are incomplete; cascade suffix void is the bounded safe path",
        )

    return RetractionDecision(
        RETRACTION_STRATEGY_CASCADE, scope,
        f"replay scope {scope.surviving_batch_count} batches / {scope.surviving_lot_count} lots "
        f"exceeds budget {effective_policy.max_recompute_batches} batches / "
        f"{effective_policy.max_recompute_lots} lots; cascade void bounds time and peak memory, "
        "downstream shifts can be re-committed from source data",
    )
