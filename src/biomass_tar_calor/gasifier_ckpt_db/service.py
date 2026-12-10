from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Sequence

from biomass_tar_calor.catalyst_step_acc.contracts import CalorificModelState
from biomass_tar_calor.gasifier_ckpt_db.contracts import (
    BatchReplaySource,
    BulkRetractionReport,
    CommitBatchRequest,
    CommitBatchResult,
    GasifierVersionRow,
    IdempotencyMismatchError,
    ReactorBatchRecord,
    RetractionImpactScope,
    RetractionLedgerReport,
    RetractionPolicy,
    RollbackReport,
    SlagHoldRecord,
    VersionConflictError,
)
from biomass_tar_calor.gasifier_ckpt_db.retraction import (
    RETRACTION_STRATEGY_AUTO,
    RETRACTION_STRATEGY_CASCADE,
    RETRACTION_STRATEGY_RECOMPUTE,
    RETRACTION_STRATEGY_SNAPSHOT,
    RebuildExecutor,
    build_retraction_scope,
    decide_retraction_strategy,
)

SCHEMA_STMTS = (
    "CREATE TABLE IF NOT EXISTS gasifier_versions ("
    "version INTEGER PRIMARY KEY, policy_version INTEGER NOT NULL, batch_key TEXT NOT NULL, "
    "status TEXT NOT NULL, weighted_lhv_kj_nm3 TEXT NOT NULL, total_energy_kj TEXT NOT NULL, "
    "total_flow_nm3 TEXT NOT NULL, active_lot_count INTEGER NOT NULL, model_state_json TEXT NOT NULL, "
    "created_at_ms INTEGER NOT NULL, parent_version INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS reactor_batches ("
    "batch_key TEXT PRIMARY KEY, version INTEGER NOT NULL, policy_version INTEGER NOT NULL, "
    "payload_digest TEXT NOT NULL, status TEXT NOT NULL, lot_keys_json TEXT NOT NULL, "
    "retract_reason TEXT, FOREIGN KEY (version) REFERENCES gasifier_versions(version))",
    "CREATE TABLE IF NOT EXISTS slag_holds ("
    "hold_id INTEGER PRIMARY KEY AUTOINCREMENT, version INTEGER NOT NULL, reactor_id TEXT NOT NULL, "
    "policy_version INTEGER NOT NULL, attenuation_weight REAL NOT NULL, quarantined INTEGER NOT NULL, "
    "reason TEXT NOT NULL, FOREIGN KEY (version) REFERENCES gasifier_versions(version))",
    "CREATE TABLE IF NOT EXISTS batch_replay_sources ("
    "batch_key TEXT PRIMARY KEY, policy_version INTEGER NOT NULL, micro_batch_size INTEGER NOT NULL, "
    "lots_json TEXT NOT NULL, weight_map_json TEXT NOT NULL, slag_decisions_json TEXT NOT NULL, "
    "acc_config_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL, "
    "FOREIGN KEY (batch_key) REFERENCES reactor_batches(batch_key))",
)

INSERT_VERSION_SQL = (
    "INSERT INTO gasifier_versions (version, policy_version, batch_key, status, "
    "weighted_lhv_kj_nm3, total_energy_kj, total_flow_nm3, active_lot_count, "
    "model_state_json, created_at_ms, parent_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


class GasifierCkptDbService:
    """SQLite WAL checkpoint ledger with BEGIN IMMEDIATE locking, idempotency, and rollback."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._init_schema()

    def _configure_connection(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON")
        if self._db_path != ":memory:":
            cur.execute("PRAGMA journal_mode = WAL")
            cur.execute("PRAGMA synchronous = NORMAL")
        cur.execute("PRAGMA busy_timeout = 5000")

    def _insert_version(
        self, version: int, policy_version: int, batch_key: str, status: str,
        lhv: str, energy: str, flow: str, active_count: int,
        state: CalorificModelState, parent_version: int,
    ) -> None:
        self._conn.execute(
            INSERT_VERSION_SQL,
            (
                version, policy_version, batch_key, status, lhv, energy, flow, active_count,
                json.dumps(state.to_dict(), sort_keys=True), int(time.time() * 1000), parent_version,
            ),
        )

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in SCHEMA_STMTS:
                    self._conn.execute(stmt)
                if self._conn.execute("SELECT COUNT(*) AS cnt FROM gasifier_versions").fetchone()["cnt"] == 0:
                    genesis = CalorificModelState(step=0, policy_version=1, weights=(0.15, 0.12, 0.08, 0.05), bias=1.0)
                    self._insert_version(0, 1, "__genesis__", "active", "0.000000000", "0.000000000", "0.000000000", 0, genesis, 0)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_version(self, row: sqlite3.Row) -> GasifierVersionRow:
        return GasifierVersionRow(
            version=int(row["version"]),
            policy_version=int(row["policy_version"]),
            batch_key=str(row["batch_key"]),
            status=str(row["status"]),
            weighted_lhv_kj_nm3=str(row["weighted_lhv_kj_nm3"]),
            total_energy_kj=str(row["total_energy_kj"]),
            total_flow_nm3=str(row["total_flow_nm3"]),
            active_lot_count=int(row["active_lot_count"]),
            model_state=CalorificModelState.from_dict(json.loads(row["model_state_json"])),
            created_at_ms=int(row["created_at_ms"]),
            parent_version=int(row["parent_version"]),
        )

    def get_latest_version(self) -> GasifierVersionRow:
        """Return the single current active checkpoint.

        Voided/retracted batches and superseded historical versions are never
        returned as active: every mutation transaction fences all other rows to
        ``superseded``/``retracted`` and this query filters ``status='active'``.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM gasifier_versions WHERE status = 'active' "
                "ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:  # defensive: every ledger mutation inserts an active head
                row = self._conn.execute(
                    "SELECT * FROM gasifier_versions ORDER BY version DESC LIMIT 1"
                ).fetchone()
            return self._row_to_version(row)

    def get_active_versions(self) -> list[GasifierVersionRow]:
        """All rows currently marked active (normally exactly one)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM gasifier_versions WHERE status = 'active' ORDER BY version ASC"
            ).fetchall()
            return [self._row_to_version(r) for r in rows]

    def get_retraction_scope(self, batch_key: str) -> RetractionImpactScope:
        """Compute the impact scope of retracting one committed batch."""
        with self._lock:
            batch_row = self._conn.execute(
                "SELECT * FROM reactor_batches WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if batch_row is None:
                raise ValueError(f"Batch key '{batch_key}' not found")
            chain = self._committed_chain_rows_locked()
            return build_retraction_scope(
                target_batch_keys=(batch_key,),
                target_versions=(int(batch_row["version"]),),
                chain_rows=chain,
            )

    def _committed_chain_rows_locked(self) -> list[tuple[str, int, str]]:
        rows = self._conn.execute(
            "SELECT batch_key, version, lot_keys_json FROM reactor_batches "
            "WHERE status = 'committed' ORDER BY version ASC"
        ).fetchall()
        return [(str(r["batch_key"]), int(r["version"]), str(r["lot_keys_json"])) for r in rows]

    def _fence_active_versions_locked(self, new_version: int) -> None:
        """Keep exactly one active checkpoint: the newly inserted head."""
        self._conn.execute(
            "UPDATE gasifier_versions SET status = 'superseded' "
            "WHERE status = 'active' AND version <> ?",
            (new_version,),
        )

    def get_version(self, version: int) -> GasifierVersionRow | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM gasifier_versions WHERE version = ?", (version,)).fetchone()
            return None if row is None else self._row_to_version(row)

    def list_versions(self, limit: int = 50) -> list[GasifierVersionRow]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM gasifier_versions ORDER BY version ASC LIMIT ?", (limit,)).fetchall()
            return [self._row_to_version(r) for r in rows]

    def list_slag_holds(self, version: int | None = None) -> list[SlagHoldRecord]:
        with self._lock:
            if version is None:
                rows = self._conn.execute("SELECT * FROM slag_holds ORDER BY hold_id ASC").fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM slag_holds WHERE version = ? ORDER BY hold_id ASC", (version,)).fetchall()
            return [
                SlagHoldRecord(
                    hold_id=int(r["hold_id"]), version=int(r["version"]), reactor_id=str(r["reactor_id"]),
                    policy_version=int(r["policy_version"]), attenuation_weight=float(r["attenuation_weight"]),
                    quarantined=bool(r["quarantined"]), reason=str(r["reason"]),
                )
                for r in rows
            ]

    def get_batch_record(self, batch_key: str) -> ReactorBatchRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM reactor_batches WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None:
                return None
            return ReactorBatchRecord(
                batch_key=str(row["batch_key"]), version=int(row["version"]),
                policy_version=int(row["policy_version"]), payload_digest=str(row["payload_digest"]),
                status=str(row["status"]), lot_keys=tuple(json.loads(row["lot_keys_json"])),
                retract_reason=row["retract_reason"],
            )

    def commit_batch(self, request: CommitBatchRequest) -> CommitBatchResult:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM reactor_batches WHERE batch_key = ?", (request.batch_key,)).fetchone()
                if existing is not None:
                    if str(existing["payload_digest"]) != request.payload_digest:
                        raise IdempotencyMismatchError(request.batch_key, str(existing["payload_digest"]), request.payload_digest)
                    ver_row = self._conn.execute("SELECT * FROM gasifier_versions WHERE version = ?", (int(existing["version"]),)).fetchone()
                    self._conn.execute("COMMIT")
                    return CommitBatchResult(version_row=self._row_to_version(ver_row), idempotent_replay=True)

                latest = self._conn.execute("SELECT * FROM gasifier_versions ORDER BY version DESC LIMIT 1").fetchone()
                current_version = int(latest["version"])
                if request.expected_version != current_version:
                    raise VersionConflictError(request.expected_version, current_version)

                next_version = current_version + 1
                self._insert_version(
                    next_version, request.policy_version, request.batch_key, "active",
                    str(request.ledger.weighted_lhv_kj_nm3), str(request.ledger.total_energy_kj),
                    str(request.ledger.total_flow_nm3), request.ledger.active_lot_count,
                    request.model_state, current_version,
                )
                self._fence_active_versions_locked(next_version)
                self._conn.execute(
                    "INSERT INTO reactor_batches (batch_key, version, policy_version, payload_digest, status, lot_keys_json, retract_reason) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (request.batch_key, next_version, request.policy_version, request.payload_digest, "committed", json.dumps(list(request.ledger.lot_keys)), None),
                )
                if request.replay_source is not None:
                    src = request.replay_source
                    self._conn.execute(
                        "INSERT INTO batch_replay_sources (batch_key, policy_version, micro_batch_size, lots_json, "
                        "weight_map_json, slag_decisions_json, acc_config_json, created_at_ms) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            src.batch_key, src.policy_version, src.micro_batch_size, src.lots_json,
                            src.weight_map_json, src.slag_decisions_json, src.acc_config_json,
                            int(time.time() * 1000),
                        ),
                    )
                for decision in request.slag_audit.decisions:
                    if decision.quarantined or decision.attenuation_weight < 1.0:
                        self._conn.execute(
                            "INSERT INTO slag_holds (version, reactor_id, policy_version, attenuation_weight, quarantined, reason) VALUES (?, ?, ?, ?, ?, ?)",
                            (next_version, decision.reactor_id, decision.policy_version, decision.attenuation_weight, 1 if decision.quarantined else 0, decision.reason),
                        )
                inserted = self._conn.execute("SELECT * FROM gasifier_versions WHERE version = ?", (next_version,)).fetchone()
                self._conn.execute("COMMIT")
                return CommitBatchResult(version_row=self._row_to_version(inserted), idempotent_replay=False)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version: int, reason: str = "operator_rollback") -> RollbackReport:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target_row = self._conn.execute("SELECT * FROM gasifier_versions WHERE version = ?", (target_version,)).fetchone()
                if target_row is None:
                    raise ValueError(f"Target checkpoint version {target_version} does not exist")
                latest = self._conn.execute("SELECT * FROM gasifier_versions ORDER BY version DESC LIMIT 1").fetchone()
                next_version = int(latest["version"]) + 1
                next_policy = max(int(latest["policy_version"]), int(target_row["policy_version"])) + 1

                inv_rows = self._conn.execute(
                    "SELECT batch_key FROM reactor_batches WHERE version > ? AND status = 'committed' ORDER BY version ASC",
                    (target_version,),
                ).fetchall()
                invalidated_keys = tuple(str(r["batch_key"]) for r in inv_rows)
                self._conn.execute(
                    "UPDATE reactor_batches SET status = 'rolled_back', retract_reason = ? WHERE version > ? AND status = 'committed'",
                    (reason, target_version),
                )
                self._conn.execute("UPDATE gasifier_versions SET status = 'superseded' WHERE version > ? AND status = 'active'", (target_version,))

                target_state = CalorificModelState.from_dict(json.loads(target_row["model_state_json"]))
                restored = CalorificModelState(step=target_state.step, policy_version=next_policy, weights=target_state.weights, bias=target_state.bias)
                self._insert_version(
                    next_version, next_policy, f"__rollback_to_v{target_version}__", "active",
                    str(target_row["weighted_lhv_kj_nm3"]), str(target_row["total_energy_kj"]),
                    str(target_row["total_flow_nm3"]), int(target_row["active_lot_count"]),
                    restored, target_version,
                )
                self._fence_active_versions_locked(next_version)
                self._conn.execute("COMMIT")
                return RollbackReport(
                    rolled_back_to_version=target_version, new_checkpoint_version=next_version,
                    new_policy_version=next_policy, restored_model_state=restored,
                    invalidated_batch_keys=invalidated_keys, reason=reason,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_reactor_batch(
        self,
        batch_key: str,
        reason: str = "late_reactor_retraction",
        strategy: str = RETRACTION_STRATEGY_AUTO,
        retraction_policy: RetractionPolicy | None = None,
        rebuild_fn: RebuildExecutor | None = None,
    ) -> RetractionLedgerReport:
        """Retract one committed batch through the impact-scope adjudication entry.

        Backward-compatible with the historical positional call
        ``retract_reactor_batch(batch_key, reason)``. The auto decision either
        restores the exact parent snapshot (last batch), streams a precise
        replay of every surviving shift (bounded scope), or cascade-voids the
        affected suffix (massive scope).
        """
        bulk = self._retract_set(
            keys=(batch_key,),
            reason=reason,
            requested_strategy=strategy,
            policy=retraction_policy,
            rebuild_fn=rebuild_fn,
        )
        return RetractionLedgerReport(
            retracted_batch_key=batch_key,
            new_checkpoint_version=bulk.new_checkpoint_version,
            new_policy_version=bulk.new_policy_version,
            restored_model_state=bulk.restored_model_state,
            retracted_lot_keys=bulk.retracted_lot_keys,
            reason=reason,
            strategy=bulk.strategy,
            impact_scope=bulk.scope,
            rebuilt_ledger=bulk.rebuilt_ledger,
            invalidated_batch_keys=bulk.voided_batch_keys,
        )

    def retract_many_batches(
        self,
        batch_keys: Sequence[str],
        reason: str = "bulk_retraction",
        *,
        strategy: str = RETRACTION_STRATEGY_AUTO,
        retraction_policy: RetractionPolicy | None = None,
        rebuild_fn: RebuildExecutor | None = None,
    ) -> BulkRetractionReport:
        """Retract many committed batches in one transaction / one rebuild."""
        keys = tuple(dict.fromkeys(str(key).strip() for key in batch_keys if str(key).strip()))
        if not keys:
            raise ValueError("batch_keys must contain at least one non-empty key")
        return self._retract_set(
            keys=keys,
            reason=reason,
            requested_strategy=strategy,
            policy=retraction_policy,
            rebuild_fn=rebuild_fn,
        )

    def _retract_set(
        self,
        keys: tuple[str, ...],
        reason: str,
        requested_strategy: str,
        policy: RetractionPolicy | None,
        rebuild_fn: RebuildExecutor | None,
    ) -> BulkRetractionReport:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                batch_rows: dict[str, sqlite3.Row] = {}
                for key in keys:
                    batch_row = self._conn.execute(
                        "SELECT * FROM reactor_batches WHERE batch_key = ?", (key,)
                    ).fetchone()
                    if batch_row is None:
                        raise ValueError(f"Batch key '{key}' not found")
                    if str(batch_row["status"]) != "committed":
                        raise ValueError(
                            f"Batch key '{key}' is already '{batch_row['status']}'"
                        )
                    batch_rows[key] = batch_row

                chain = self._committed_chain_rows_locked()
                scope = build_retraction_scope(
                    target_batch_keys=keys,
                    target_versions=tuple(int(batch_rows[key]["version"]) for key in keys),
                    chain_rows=chain,
                )

                latest = self._conn.execute(
                    "SELECT * FROM gasifier_versions ORDER BY version DESC LIMIT 1"
                ).fetchone()
                next_version = int(latest["version"]) + 1
                next_policy = int(latest["policy_version"]) + 1

                active_row = self._conn.execute(
                    "SELECT * FROM gasifier_versions WHERE status = 'active' "
                    "ORDER BY version DESC LIMIT 1"
                ).fetchone()
                snapshot_eligible = (
                    len(keys) == 1
                    and len(scope.downstream_batch_keys) == 0
                    and active_row is not None
                    and int(active_row["version"]) == int(batch_rows[keys[0]]["version"])
                    and str(active_row["batch_key"]) == keys[0]
                )

                # Single set-based check (no IN-list variable limit at huge
                # batch counts): every still-committed batch must carry a source.
                missing_sources = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM reactor_batches b "
                    "LEFT JOIN batch_replay_sources s ON s.batch_key = b.batch_key "
                    "WHERE b.status = 'committed' AND s.batch_key IS NULL"
                ).fetchone()
                all_sources_available = int(missing_sources["c"]) == 0

                decision = decide_retraction_strategy(
                    requested_strategy=requested_strategy,
                    policy=policy,
                    scope=scope,
                    snapshot_eligible=snapshot_eligible,
                    all_sources_available=all_sources_available,
                )
                strategy = decision.strategy

                if strategy == RETRACTION_STRATEGY_SNAPSHOT:
                    report = self._apply_snapshot_retraction(
                        keys[0], reason, batch_rows[keys[0]], scope, next_version, next_policy
                    )
                elif strategy == RETRACTION_STRATEGY_CASCADE:
                    report = self._apply_cascade_retraction(
                        keys, reason, scope, next_version, next_policy
                    )
                else:
                    if rebuild_fn is None:
                        raise ValueError(
                            "Exact recompute retraction requires a rebuild executor; "
                            "use GasifierCalorPipeline.retract_batch"
                        )
                    report = self._apply_recompute_retraction(
                        keys, reason, scope, next_version, next_policy, rebuild_fn
                    )

                self._conn.execute("COMMIT")
                return report
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _stamped_state(self, state: CalorificModelState, next_policy: int) -> CalorificModelState:
        return CalorificModelState(
            step=state.step,
            policy_version=next_policy,
            weights=state.weights,
            bias=state.bias,
        )

    def _lot_keys_for(self, keys: Sequence[str]) -> tuple[str, ...]:
        collected: list[str] = []
        for key in keys:
            row = self._conn.execute(
                "SELECT lot_keys_json FROM reactor_batches WHERE batch_key = ?", (key,)
            ).fetchone()
            if row is not None:
                collected.extend(json.loads(str(row["lot_keys_json"])))
        return tuple(collected)

    def _apply_snapshot_retraction(
        self,
        key: str,
        reason: str,
        batch_row: sqlite3.Row,
        scope: RetractionImpactScope,
        next_version: int,
        next_policy: int,
    ) -> BulkRetractionReport:
        ver_num = int(batch_row["version"])
        ver_row = self._conn.execute(
            "SELECT * FROM gasifier_versions WHERE version = ?", (ver_num,)
        ).fetchone()
        parent_ver = int(ver_row["parent_version"])
        parent_row = self._conn.execute(
            "SELECT * FROM gasifier_versions WHERE version = ?", (parent_ver,)
        ).fetchone()
        if parent_row is None:
            raise ValueError(f"Parent checkpoint version {parent_ver} of batch '{key}' does not exist")

        self._conn.execute(
            "UPDATE reactor_batches SET status = 'retracted', retract_reason = ? WHERE batch_key = ?",
            (reason, key),
        )
        self._conn.execute(
            "UPDATE gasifier_versions SET status = 'retracted' WHERE version = ?", (ver_num,)
        )

        parent_state = CalorificModelState.from_dict(json.loads(parent_row["model_state_json"]))
        restored = self._stamped_state(parent_state, next_policy)
        self._insert_version(
            next_version, next_policy, f"__retract_{key}__", "active",
            str(parent_row["weighted_lhv_kj_nm3"]), str(parent_row["total_energy_kj"]),
            str(parent_row["total_flow_nm3"]), int(parent_row["active_lot_count"]),
            restored, parent_ver,
        )
        self._fence_active_versions_locked(next_version)
        return BulkRetractionReport(
            retracted_batch_keys=(key,),
            new_checkpoint_version=next_version,
            new_policy_version=next_policy,
            restored_model_state=restored,
            strategy=RETRACTION_STRATEGY_SNAPSHOT,
            scope=scope,
            retracted_lot_keys=tuple(json.loads(str(batch_row["lot_keys_json"]))),
            reason=reason,
            voided_batch_keys=(key,),
        )

    def _apply_cascade_retraction(
        self,
        keys: tuple[str, ...],
        reason: str,
        scope: RetractionImpactScope,
        next_version: int,
        next_policy: int,
    ) -> BulkRetractionReport:
        requested = set(keys)
        suffix = scope.affected_batch_keys
        chain_map = {
            key: (version, lots_json)
            for key, version, lots_json in self._committed_chain_rows_locked()
        }
        primary = suffix[0]

        for key in suffix:
            ver_num = chain_map[key][0]
            row_reason = reason if key in requested else f"cascade_void_from:{primary}:{reason}"
            self._conn.execute(
                "UPDATE reactor_batches SET status = 'retracted', retract_reason = ? WHERE batch_key = ?",
                (row_reason, key),
            )
            self._conn.execute(
                "UPDATE gasifier_versions SET status = 'retracted' WHERE version = ?", (ver_num,)
            )

        origin_ver = chain_map[primary][0]
        origin_row = self._conn.execute(
            "SELECT * FROM gasifier_versions WHERE version = ?", (origin_ver,)
        ).fetchone()
        parent_ver = int(origin_row["parent_version"])
        parent_row = self._conn.execute(
            "SELECT * FROM gasifier_versions WHERE version = ?", (parent_ver,)
        ).fetchone()
        if parent_row is None:
            raise ValueError(f"Pre-cascade checkpoint version {parent_ver} does not exist")

        parent_state = CalorificModelState.from_dict(json.loads(parent_row["model_state_json"]))
        restored = self._stamped_state(parent_state, next_policy)
        head_key = f"__cascade_{primary}__"
        self._insert_version(
            next_version, next_policy, head_key, "active",
            str(parent_row["weighted_lhv_kj_nm3"]), str(parent_row["total_energy_kj"]),
            str(parent_row["total_flow_nm3"]), int(parent_row["active_lot_count"]),
            restored, parent_ver,
        )
        self._fence_active_versions_locked(next_version)
        return BulkRetractionReport(
            retracted_batch_keys=keys,
            new_checkpoint_version=next_version,
            new_policy_version=next_policy,
            restored_model_state=restored,
            strategy=RETRACTION_STRATEGY_CASCADE,
            scope=scope,
            retracted_lot_keys=self._lot_keys_for(keys),
            reason=reason,
            voided_batch_keys=suffix,
        )

    def _source_stream(self):
        """Stream replay sources of every currently-committed batch in chain order.

        Called after the retracted targets have been marked ``retracted``, so
        the committed join yields exactly the surviving chain. One cursor row
        at a time keeps peak memory proportional to the largest batch payload.
        """
        cursor = self._conn.execute(
            "SELECT s.batch_key, s.policy_version, s.micro_batch_size, s.lots_json, "
            "s.weight_map_json, s.slag_decisions_json, s.acc_config_json "
            "FROM batch_replay_sources s "
            "JOIN reactor_batches b ON b.batch_key = s.batch_key "
            "WHERE b.status = 'committed' ORDER BY b.version ASC"
        )

        def _stream():
            for row in cursor:
                yield BatchReplaySource(
                    batch_key=str(row["batch_key"]),
                    policy_version=int(row["policy_version"]),
                    micro_batch_size=int(row["micro_batch_size"]),
                    lots_json=str(row["lots_json"]),
                    weight_map_json=str(row["weight_map_json"]),
                    slag_decisions_json=str(row["slag_decisions_json"]),
                    acc_config_json=str(row["acc_config_json"]),
                )

        return _stream()

    def _reinsert_rebuilt_slag_holds(self, head_version: int) -> None:
        rows = self._conn.execute(
            "SELECT s.slag_decisions_json AS slag_decisions_json "
            "FROM batch_replay_sources s "
            "JOIN reactor_batches b ON b.batch_key = s.batch_key "
            "WHERE b.status = 'committed'"
        ).fetchall()
        for row in rows:
            for decision in json.loads(str(row["slag_decisions_json"])):
                weight = float(decision.get("attenuation_weight", 1.0))
                quarantined = bool(decision.get("quarantined", False))
                if quarantined or weight < 1.0:
                    self._conn.execute(
                        "INSERT INTO slag_holds (version, reactor_id, policy_version, "
                        "attenuation_weight, quarantined, reason) VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            head_version,
                            str(decision["reactor_id"]),
                            int(decision.get("policy_version", 1)),
                            weight,
                            1 if quarantined else 0,
                            str(decision.get("reason", "")),
                        ),
                    )

    def _apply_recompute_retraction(
        self,
        keys: tuple[str, ...],
        reason: str,
        scope: RetractionImpactScope,
        next_version: int,
        next_policy: int,
        rebuild_fn: RebuildExecutor,
    ) -> BulkRetractionReport:
        for key in keys:
            target_row = self._conn.execute(
                "SELECT version FROM reactor_batches WHERE batch_key = ?", (key,)
            ).fetchone()
            self._conn.execute(
                "UPDATE reactor_batches SET status = 'retracted', retract_reason = ? "
                "WHERE batch_key = ?",
                (reason, key),
            )
            self._conn.execute(
                "UPDATE gasifier_versions SET status = 'retracted' WHERE version = ?",
                (int(target_row["version"]),),
            )

        genesis_row = self._conn.execute(
            "SELECT model_state_json FROM gasifier_versions WHERE version = 0"
        ).fetchone()
        if genesis_row is None:
            raise ValueError("Genesis checkpoint version 0 is missing; cannot rebuild trajectory")
        origin_state = CalorificModelState.from_dict(json.loads(str(genesis_row["model_state_json"])))

        # The executor consumes the stream fully; payloads are parsed one batch
        # at a time so peak Python memory stays proportional to the largest
        # surviving batch rather than the whole history.
        checkpoint = rebuild_fn(self._source_stream(), origin_state)

        restored = self._stamped_state(checkpoint.model_state, next_policy)
        head_key = f"__retract_{keys[0]}__"
        self._insert_version(
            next_version, next_policy, head_key, "active",
            str(checkpoint.ledger.weighted_lhv_kj_nm3),
            str(checkpoint.ledger.total_energy_kj),
            str(checkpoint.ledger.total_flow_nm3),
            checkpoint.ledger.active_lot_count,
            restored,
            next_version - 1,
        )
        self._fence_active_versions_locked(next_version)
        self._reinsert_rebuilt_slag_holds(next_version)

        return BulkRetractionReport(
            retracted_batch_keys=keys,
            new_checkpoint_version=next_version,
            new_policy_version=next_policy,
            restored_model_state=restored,
            strategy=RETRACTION_STRATEGY_RECOMPUTE,
            scope=scope,
            retracted_lot_keys=self._lot_keys_for(keys),
            reason=reason,
            rebuilt_ledger=checkpoint.ledger,
            voided_batch_keys=keys,
        )
