from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

from biomass_tar_calor.catalyst_step_acc.contracts import AccumulatorConfig, CalorificModelState
from biomass_tar_calor.catalyst_step_acc.service import CatalystStepAccService
from biomass_tar_calor.gasifier_ckpt_db.contracts import (
    BatchReplaySource,
    BulkRetractionReport,
    CommitBatchRequest,
    GasifierVersionRow,
    RebuiltCheckpoint,
    RetractionLedgerReport,
    RetractionPolicy,
    RollbackReport,
)
from biomass_tar_calor.gasifier_ckpt_db.service import GasifierCkptDbService
from biomass_tar_calor.reactor_shard_sum.service import ReactorShardSumService
from biomass_tar_calor.slag_outlier_gate.contracts import SlagGatePolicy
from biomass_tar_calor.slag_outlier_gate.service import SlagOutlierGateService
from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord, WindowPolicy
from biomass_tar_calor.syngas_lot_reader.service import SyngasLotReaderService
from biomass_tar_calor.tar_caloric_align.contracts import CaloricAnchorStats
from biomass_tar_calor.tar_caloric_align.service import TarCaloricAlignService


@dataclass(frozen=True)
class PipelineCommitResponse:
    batch_key: str
    idempotent_replay: bool
    version_row: GasifierVersionRow
    reader_summary: dict[str, Any]
    alignment_summary: dict[str, Any]
    ledger_summary: dict[str, Any]
    slag_summary: dict[str, Any]
    step_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "idempotent_replay": self.idempotent_replay,
            "version": self.version_row.to_dict(),
            "reader": self.reader_summary,
            "alignment": self.alignment_summary,
            "ledger": self.ledger_summary,
            "slag_gate": self.slag_summary,
            "catalyst_step": self.step_summary,
        }


class GasifierCalorPipeline:
    """End-to-end orchestrator wiring lot slicing, alignment, reduction, gating, and checkpoints."""

    def __init__(
        self,
        db_path: str = ":memory:",
        slag_policy: SlagGatePolicy | None = None,
        acc_config: AccumulatorConfig | None = None,
    ) -> None:
        self.reader = SyngasLotReaderService()
        self.aligner = TarCaloricAlignService()
        self.reducer = ReactorShardSumService()
        self.db = GasifierCkptDbService(db_path=db_path)

        latest = self.db.get_latest_version()
        base_policy = slag_policy or SlagGatePolicy(policy_version=latest.policy_version)
        if base_policy.policy_version < latest.policy_version:
            base_policy = SlagGatePolicy(policy_version=latest.policy_version)
        self.slag_gate = SlagOutlierGateService(policy=base_policy)
        self.accumulator = CatalystStepAccService(
            config=acc_config,
            initial_state=latest.model_state,
        )

    def close(self) -> None:
        self.db.close()

    def current_status(self) -> dict[str, Any]:
        latest = self.db.get_latest_version()
        return {
            "latest_version": latest.to_dict(),
            "active_policy_version": self.slag_gate.active_policy_version,
            "pending_accumulator_lots": self.accumulator.pending_lot_count,
            "slag_holds_count": len(self.db.list_slag_holds()),
        }

    def commit_micro_batches(
        self,
        batch_key: str,
        raw_lots: Sequence[Mapping[str, object] | SyngasLotRecord],
        window_policy: WindowPolicy,
        submitted_policy_version: int | None = None,
        expected_version: int | None = None,
        micro_batch_size: int = 4,
    ) -> PipelineCommitResponse:
        latest = self.db.get_latest_version()
        policy_ver = latest.policy_version if submitted_policy_version is None else submitted_policy_version
        exp_ver = latest.version if expected_version is None else expected_version

        reader_report = self.reader.filter_and_order(raw_lots, window_policy)
        slices = self.reader.slice_micro_batches(raw_lots, window_policy, micro_batch_size=micro_batch_size)
        digest = self.reader.compute_canonical_digest(reader_report.active_lots)

        merged_stats: CaloricAnchorStats | None = None
        raw_shards = []
        for sl in slices:
            part_stats = self.aligner.compute_anchor_stats(sl.active_lots)
            merged_stats = (
                part_stats
                if merged_stats is None
                else self.aligner.merge_anchor_stats(merged_stats, part_stats)
            )
            raw_shards.append(self.reducer.build_contributions(sl.active_lots))

        raw_ledger = self.reducer.merge_contribution_shards(raw_shards)
        slag_audit = self.slag_gate.evaluate_ledger(raw_ledger, submitted_policy_version=policy_ver)

        weighted_shards = [
            self.reducer.build_contributions(sl.active_lots, reactor_weights=slag_audit.weight_map)
            for sl in slices
        ]
        weighted_ledger = self.reducer.merge_contribution_shards(weighted_shards)

        self.accumulator.clear_pending()
        final_pack = self.aligner.align_lots(reader_report.active_lots, stats=merged_stats)
        for sl in slices:
            part_pack = self.aligner.align_lots(sl.active_lots, stats=merged_stats)
            grad_shard = self.accumulator.compute_grad_shard(
                part_pack.rows,
                policy_version=policy_ver,
                reactor_weights=slag_audit.weight_map,
            )
            self.accumulator.accumulate_shard(grad_shard)

        previous_state = self.accumulator.state
        step_outcome = self.accumulator.finalize_step(expected_policy_version=policy_ver)

        replay_source = BatchReplaySource(
            batch_key=batch_key,
            policy_version=policy_ver,
            micro_batch_size=micro_batch_size,
            lots_json=json.dumps(
                [lot.to_dict() for lot in reader_report.active_lots],
                sort_keys=True,
                separators=(",", ":"),
            ),
            weight_map_json=json.dumps(dict(slag_audit.weight_map), sort_keys=True),
            slag_decisions_json=json.dumps(
                [decision.to_dict() for decision in slag_audit.decisions],
                sort_keys=True,
                separators=(",", ":"),
            ),
            acc_config_json=json.dumps(asdict(self.accumulator.config), sort_keys=True),
        )

        commit_req = CommitBatchRequest(
            batch_key=batch_key,
            payload_digest=digest,
            expected_version=exp_ver,
            policy_version=policy_ver,
            ledger=weighted_ledger,
            model_state=step_outcome.new_state,
            slag_audit=slag_audit,
            replay_source=replay_source,
        )
        try:
            commit_res = self.db.commit_batch(commit_req)
        except Exception:
            self.accumulator.reset_for_epoch(previous_state.policy_version, previous_state)
            raise

        if commit_res.idempotent_replay:
            self.accumulator.reset_for_epoch(
                commit_res.version_row.policy_version,
                commit_res.version_row.model_state,
            )

        return PipelineCommitResponse(
            batch_key=batch_key,
            idempotent_replay=commit_res.idempotent_replay,
            version_row=commit_res.version_row,
            reader_summary=reader_report.summary_dict(),
            alignment_summary=final_pack.to_summary(),
            ledger_summary=weighted_ledger.to_dict(),
            slag_summary=slag_audit.to_dict(),
            step_summary=step_outcome.to_dict(),
        )

    def rollback_version(self, target_version: int, reason: str = "operator_rollback") -> RollbackReport:
        report = self.db.rollback_to_version(target_version=target_version, reason=reason)
        self.accumulator.reset_for_epoch(report.new_policy_version, report.restored_model_state)
        self.slag_gate.advance_policy_version(report.new_policy_version)
        return report

    def retract_batch(
        self,
        batch_key: str,
        reason: str = "late_reactor_retraction",
        strategy: str = "auto",
        retraction_policy: RetractionPolicy | None = None,
    ) -> RetractionLedgerReport:
        """Retract via the ledger's scope adjudication entry.

        ``auto`` rebuilds the surviving shift trajectories exactly when the
        impact scope is bounded and replay sources exist, otherwise cascade
        voids the affected suffix. Pass ``strategy="recompute"`` /
        ``"cascade"`` / ``"snapshot"`` to force a path.
        """
        report = self.db.retract_reactor_batch(
            batch_key=batch_key,
            reason=reason,
            strategy=strategy,
            retraction_policy=retraction_policy,
            rebuild_fn=self._rebuild_from_sources,
        )
        self.accumulator.reset_for_epoch(report.new_policy_version, report.restored_model_state)
        self.slag_gate.advance_policy_version(report.new_policy_version)
        return report

    def retract_batches(
        self,
        batch_keys: Sequence[str],
        reason: str = "bulk_retraction",
        strategy: str = "auto",
        retraction_policy: RetractionPolicy | None = None,
    ) -> BulkRetractionReport:
        """Retract many batches in one transaction with a single rebuild."""
        report = self.db.retract_many_batches(
            batch_keys,
            reason=reason,
            strategy=strategy,
            retraction_policy=retraction_policy,
            rebuild_fn=self._rebuild_from_sources,
        )
        self.accumulator.reset_for_epoch(report.new_policy_version, report.restored_model_state)
        self.slag_gate.advance_policy_version(report.new_policy_version)
        return report

    def _rebuild_from_sources(
        self,
        sources: Iterable[BatchReplaySource],
        origin_state: CalorificModelState,
    ) -> RebuiltCheckpoint:
        """Stream surviving batch sources and replay the exact shift trajectory.

        Mirrors :meth:`commit_micro_batches` per surviving batch: canonical
        micro slicing, merged centered anchor stats, alignment, gradient shards
        under the persisted slag weight map and accumulator config, and one
        finalized model step per shift. Lot payloads are parsed one batch at a
        time; the cumulative exact ledger is the canonical re-reduction of all
        surviving weighted leaves.
        """
        accumulator: CatalystStepAccService | None = None
        cumulative_shards: list[tuple[Any, ...]] = []
        replayed_batch_count = 0

        for source in sources:
            if accumulator is None:
                # Honor the exact accumulator configuration recorded at commit
                # time so a rebuild is self-contained (e.g. across process reopen).
                persisted_config = AccumulatorConfig(**json.loads(source.acc_config_json))
                accumulator = CatalystStepAccService(config=persisted_config, initial_state=origin_state)
            if accumulator.state.policy_version != source.policy_version:
                accumulator.reset_for_epoch(source.policy_version, accumulator.state)

            lots = [SyngasLotRecord(**item) for item in json.loads(source.lots_json)]
            weight_map = json.loads(source.weight_map_json)
            micro_size = source.micro_batch_size if source.micro_batch_size > 0 else 4
            active = sorted(lots, key=lambda lot: lot.canonical_key())
            slices = [active[i : i + micro_size] for i in range(0, len(active), micro_size)]
            if not slices:
                slices = [()]

            merged_stats: CaloricAnchorStats | None = None
            for chunk in slices:
                part_stats = self.aligner.compute_anchor_stats(chunk)
                merged_stats = (
                    part_stats
                    if merged_stats is None
                    else self.aligner.merge_anchor_stats(merged_stats, part_stats)
                )

            for chunk in slices:
                pack = self.aligner.align_lots(chunk, stats=merged_stats)
                grad_shard = accumulator.compute_grad_shard(
                    pack.rows,
                    policy_version=source.policy_version,
                    reactor_weights=weight_map,
                )
                accumulator.accumulate_shard(grad_shard)

            accumulator.finalize_step(expected_policy_version=source.policy_version)
            batch_weighted_shards = [
                self.reducer.build_contributions(chunk, reactor_weights=weight_map)
                for chunk in slices
            ]
            cumulative_shards.extend(batch_weighted_shards)
            replayed_batch_count += 1

        if accumulator is None:
            # No surviving batches: the rebuilt head is the pristine origin.
            accumulator = CatalystStepAccService(config=self.accumulator.config, initial_state=origin_state)

        rebuilt_ledger = self.reducer.merge_contribution_shards(cumulative_shards)
        return RebuiltCheckpoint(
            ledger=rebuilt_ledger,
            model_state=accumulator.state,
            replayed_batch_count=replayed_batch_count,
        )

    def list_versions(self, limit: int = 50) -> list[dict[str, Any]]:
        return [row.to_dict() for row in self.db.list_versions(limit=limit)]
