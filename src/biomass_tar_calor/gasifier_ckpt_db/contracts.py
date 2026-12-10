from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from biomass_tar_calor.catalyst_step_acc.contracts import CalorificModelState
from biomass_tar_calor.reactor_shard_sum.contracts import QuantizedEnergyLedger
from biomass_tar_calor.slag_outlier_gate.contracts import SlagAuditBatch


# Retraction adjudication strategies.
RETRACTION_STRATEGY_AUTO = "auto"
RETRACTION_STRATEGY_SNAPSHOT = "snapshot"
RETRACTION_STRATEGY_RECOMPUTE = "recompute"
RETRACTION_STRATEGY_CASCADE = "cascade"
RETRACTION_STRATEGIES: tuple[str, ...] = (
    RETRACTION_STRATEGY_AUTO,
    RETRACTION_STRATEGY_SNAPSHOT,
    RETRACTION_STRATEGY_RECOMPUTE,
    RETRACTION_STRATEGY_CASCADE,
)


class VersionConflictError(RuntimeError):
    """Raised on optimistic lock version mismatch during checkpoint commit."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict: expected version {expected_version}, found {actual_version}"
        )


class IdempotencyMismatchError(ValueError):
    """Raised when an existing batch_key is re-submitted with a different payload digest."""

    def __init__(self, batch_key: str, existing_digest: str, submitted_digest: str) -> None:
        self.batch_key = batch_key
        self.existing_digest = existing_digest
        self.submitted_digest = submitted_digest
        super().__init__(
            f"Batch key '{batch_key}' already committed with digest {existing_digest[:12]}, "
            f"cannot overwrite with {submitted_digest[:12]}"
        )


@dataclass(frozen=True)
class CommitBatchRequest:
    batch_key: str
    payload_digest: str
    expected_version: int
    policy_version: int
    ledger: QuantizedEnergyLedger
    model_state: CalorificModelState
    slag_audit: SlagAuditBatch
    replay_source: BatchReplaySource | None = None


@dataclass(frozen=True)
class GasifierVersionRow:
    version: int
    policy_version: int
    batch_key: str
    status: str
    weighted_lhv_kj_nm3: str
    total_energy_kj: str
    total_flow_nm3: str
    active_lot_count: int
    model_state: CalorificModelState
    created_at_ms: int
    parent_version: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "policy_version": self.policy_version,
            "batch_key": self.batch_key,
            "status": self.status,
            "weighted_lhv_kj_nm3": self.weighted_lhv_kj_nm3,
            "total_energy_kj": self.total_energy_kj,
            "total_flow_nm3": self.total_flow_nm3,
            "active_lot_count": self.active_lot_count,
            "model_state": self.model_state.to_dict(),
            "created_at_ms": self.created_at_ms,
            "parent_version": self.parent_version,
        }


@dataclass(frozen=True)
class ReactorBatchRecord:
    batch_key: str
    version: int
    policy_version: int
    payload_digest: str
    status: str
    lot_keys: tuple[str, ...]
    retract_reason: str | None = None


@dataclass(frozen=True)
class SlagHoldRecord:
    hold_id: int
    version: int
    reactor_id: str
    policy_version: int
    attenuation_weight: float
    quarantined: bool
    reason: str


@dataclass(frozen=True)
class CommitBatchResult:
    version_row: GasifierVersionRow
    idempotent_replay: bool


@dataclass(frozen=True)
class RollbackReport:
    rolled_back_to_version: int
    new_checkpoint_version: int
    new_policy_version: int
    restored_model_state: CalorificModelState
    invalidated_batch_keys: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rolled_back_to_version": self.rolled_back_to_version,
            "new_checkpoint_version": self.new_checkpoint_version,
            "new_policy_version": self.new_policy_version,
            "restored_model_state": self.restored_model_state.to_dict(),
            "invalidated_batch_keys": list(self.invalidated_batch_keys),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RetractionLedgerReport:
    retracted_batch_key: str
    new_checkpoint_version: int
    new_policy_version: int
    restored_model_state: CalorificModelState
    retracted_lot_keys: tuple[str, ...]
    reason: str
    strategy: str = RETRACTION_STRATEGY_SNAPSHOT
    impact_scope: RetractionImpactScope | None = None
    rebuilt_ledger: QuantizedEnergyLedger | None = None
    invalidated_batch_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "retracted_batch_key": self.retracted_batch_key,
            "new_checkpoint_version": self.new_checkpoint_version,
            "new_policy_version": self.new_policy_version,
            "restored_model_state": self.restored_model_state.to_dict(),
            "retracted_lot_keys": list(self.retracted_lot_keys),
            "reason": self.reason,
            "strategy": self.strategy,
            "impact_scope": self.impact_scope.to_dict() if self.impact_scope is not None else None,
            "rebuilt_ledger": self.rebuilt_ledger.to_dict() if self.rebuilt_ledger is not None else None,
            "invalidated_batch_keys": list(self.invalidated_batch_keys),
        }


@dataclass(frozen=True)
class RetractionPolicy:
    """Adjudication budget for automatic retraction strategy selection.

    A precise recompute streams and replays every surviving batch; when the
    replay scope exceeds these budgets the auto decision falls back to the
    bounded cascade-void path so latency and peak memory stay flat.
    """

    strategy: str = RETRACTION_STRATEGY_AUTO
    max_recompute_lots: int = 200_000
    max_recompute_batches: int = 50_000


@dataclass(frozen=True)
class RetractionImpactScope:
    """Impact radius of a retraction request over the committed batch chain."""

    target_batch_keys: tuple[str, ...]
    target_versions: tuple[int, ...]
    committed_batch_count: int
    # Committed batches at/after the earliest removed position: exactly the
    # suffix a cascade void would invalidate (targets + affected normal shifts).
    affected_batch_keys: tuple[str, ...]
    # Suffix batches that are NOT themselves requested for retraction.
    downstream_batch_keys: tuple[str, ...]
    downstream_lot_count: int
    # Batches that remain valid after the retraction and must be replayed for
    # the precise trajectory rebuild.
    surviving_batch_keys: tuple[str, ...]
    surviving_batch_count: int
    surviving_lot_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_batch_keys": list(self.target_batch_keys),
            "target_versions": list(self.target_versions),
            "committed_batch_count": self.committed_batch_count,
            "affected_batch_keys": list(self.affected_batch_keys),
            "affected_batch_count": len(self.affected_batch_keys),
            "downstream_batch_keys": list(self.downstream_batch_keys),
            "downstream_batch_count": len(self.downstream_batch_keys),
            "downstream_lot_count": self.downstream_lot_count,
            "surviving_batch_keys": list(self.surviving_batch_keys),
            "surviving_batch_count": self.surviving_batch_count,
            "surviving_lot_count": self.surviving_lot_count,
        }


@dataclass(frozen=True)
class RetractionDecision:
    strategy: str
    scope: RetractionImpactScope
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "reason": self.reason, "scope": self.scope.to_dict()}


@dataclass(frozen=True)
class BatchReplaySource:
    """Self-contained per-batch replay material persisted at commit time.

    The lot payloads are the canonical active lots after causal windowing and
    masking; the weight/audit/config JSON preserves the exact gating and
    accumulator configuration used by the original commit so a rebuild replays
    the surviving trajectory bit-for-bit.
    """

    batch_key: str
    policy_version: int
    micro_batch_size: int
    lots_json: str
    weight_map_json: str
    slag_decisions_json: str
    acc_config_json: str


@dataclass(frozen=True)
class RebuiltCheckpoint:
    """Result of a precise surviving-chain replay."""

    ledger: QuantizedEnergyLedger
    model_state: CalorificModelState
    replayed_batch_count: int


@dataclass(frozen=True)
class BulkRetractionReport:
    retracted_batch_keys: tuple[str, ...]
    new_checkpoint_version: int
    new_policy_version: int
    restored_model_state: CalorificModelState
    strategy: str
    scope: RetractionImpactScope
    retracted_lot_keys: tuple[str, ...]
    reason: str
    rebuilt_ledger: QuantizedEnergyLedger | None = None
    voided_batch_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "retracted_batch_keys": list(self.retracted_batch_keys),
            "new_checkpoint_version": self.new_checkpoint_version,
            "new_policy_version": self.new_policy_version,
            "restored_model_state": self.restored_model_state.to_dict(),
            "strategy": self.strategy,
            "impact_scope": self.scope.to_dict(),
            "retracted_lot_keys": list(self.retracted_lot_keys),
            "reason": self.reason,
            "rebuilt_ledger": self.rebuilt_ledger.to_dict() if self.rebuilt_ledger is not None else None,
            "voided_batch_keys": list(self.voided_batch_keys),
        }
