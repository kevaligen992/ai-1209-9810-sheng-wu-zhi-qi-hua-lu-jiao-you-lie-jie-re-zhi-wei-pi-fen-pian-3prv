from __future__ import annotations

import dataclasses
import json
import tracemalloc
import unittest

from biomass_tar_calor.calor_replay_probe.service import CalorReplayProbeService
from biomass_tar_calor.gasifier_ckpt_db import (
    GasifierCkptDbService,
    RetractionPolicy,
)
from biomass_tar_calor.http_api import GasifierApiRouter
from biomass_tar_calor.pipeline import GasifierCalorPipeline
from biomass_tar_calor.reactor_shard_sum.service import ReactorShardSumService
from biomass_tar_calor.slag_outlier_gate.contracts import SlagGatePolicy
from biomass_tar_calor.slag_outlier_gate.service import SlagOutlierGateService
from biomass_tar_calor.syngas_lot_reader.contracts import WindowPolicy


def unique_shift_lots(probe: CalorReplayProbeService, *, prefix: str, count: int, seed: int, base_ts: int):
    """Generate a shift with globally unique lot ids (the domain invariant)."""
    raw = probe.generate_synthetic_lots(count, seed=seed, base_ts=base_ts)
    return [dataclasses.replace(lot, lot_id=f"{prefix}-{lot.lot_id}") for lot in raw]


def shift_policy(lots) -> WindowPolicy:
    return WindowPolicy(
        window_start_ts=lots[0].observed_ts - 10,
        window_cutoff_ts=lots[-1].observed_ts + 10,
    )


class TestMultiShiftRetractionRebuild(unittest.TestCase):
    """The night-shift / early-fault retraction scenario from the incident."""

    def setUp(self) -> None:
        self.probe = CalorReplayProbeService()
        self.reducer = ReactorShardSumService()
        self.pipe = GasifierCalorPipeline(db_path=":memory:")

        self.early = unique_shift_lots(
            self.probe, prefix="EARLY", count=12, seed=101, base_ts=1733700000
        )
        self.normal = unique_shift_lots(
            self.probe, prefix="NORMAL", count=12, seed=202, base_ts=1733702000
        )
        self.late = unique_shift_lots(
            self.probe, prefix="LATE", count=12, seed=303, base_ts=1733704000
        )
        self.p_early = shift_policy(self.early)
        self.p_normal = shift_policy(self.normal)
        self.p_late = shift_policy(self.late)

        self.r_early = self.pipe.commit_micro_batches(
            "shift-early-fault", self.early, self.p_early, micro_batch_size=4
        )
        self.r_normal = self.pipe.commit_micro_batches(
            "shift-normal", self.normal, self.p_normal, micro_batch_size=4
        )
        self.r_late = self.pipe.commit_micro_batches(
            "shift-late", self.late, self.p_late, micro_batch_size=4
        )

    def tearDown(self) -> None:
        self.pipe.close()

    def _gate_weights(self, lots) -> dict[str, float]:
        ledger = self.reducer.reduce_lots(lots)
        gate = SlagOutlierGateService(policy=SlagGatePolicy(policy_version=1))
        return dict(gate.evaluate_ledger(ledger, submitted_policy_version=1).weight_map)

    def _cumulative_ledger(self, specs):
        shards = []
        for lots, weights, micro_size in specs:
            ordered = sorted(lots, key=lambda lot: lot.canonical_key())
            chunks = [ordered[i : i + micro_size] for i in range(0, len(ordered), micro_size)] or [()]
            for chunk in chunks:
                shards.append(self.reducer.build_contributions(chunk, reactor_weights=weights))
        return self.reducer.merge_contribution_shards(shards)

    def _reference_pipeline(self, shift_specs):
        ref = GasifierCalorPipeline(db_path=":memory:")
        try:
            for key, lots, policy, micro_size in shift_specs:
                ref.commit_micro_batches(key, lots, policy, micro_batch_size=micro_size)
            return ref, ref.db.get_latest_version()
        except Exception:
            ref.close()
            raise

    def _assert_single_active_head(self, pipe: GasifierCalorPipeline, expected_version: int) -> None:
        active = pipe.db.get_active_versions()
        self.assertEqual(len(active), 1, f"expected exactly one active row, got {[r.version for r in active]}")
        self.assertEqual(active[0].version, expected_version)
        latest = pipe.db.get_latest_version()
        self.assertEqual(latest.version, expected_version)
        self.assertEqual(latest.status, "active")

    def test_commit_fences_prior_versions_to_single_active(self) -> None:
        self._assert_single_active_head(self.pipe, self.r_late.version_row.version)
        statuses = {
            row["status"]: row["version"]
            for row in self.pipe.db._conn.execute(
                "SELECT status, MAX(version) AS version FROM gasifier_versions GROUP BY status"
            ).fetchall()
        }
        self.assertIn("active", statuses)
        active_count = self.pipe.db._conn.execute(
            "SELECT COUNT(*) AS c FROM gasifier_versions WHERE status='active'"
        ).fetchone()["c"]
        self.assertEqual(active_count, 1)

    def test_retract_early_rebuilds_normal_and_late_trajectory_and_ledger(self) -> None:
        w_normal = self._gate_weights(self.normal)
        w_late = self._gate_weights(self.late)
        expected_ledger = self._cumulative_ledger(
            [
                (self.normal, w_normal, 4),
                (self.late, w_late, 4),
            ]
        )
        ref_pipe, ref_head = self._reference_pipeline(
            [
                ("ref-normal", self.normal, self.p_normal, 4),
                ("ref-late", self.late, self.p_late, 4),
            ]
        )

        report = self.pipe.retract_batch("shift-early-fault", reason="early_analyzer_fault")

        self.assertEqual(report.strategy, "recompute")
        self.assertEqual(report.new_policy_version, 2)
        self.assertEqual(report.new_checkpoint_version, 4)
        self._assert_single_active_head(self.pipe, 4)

        head = self.pipe.db.get_latest_version()
        self.assertEqual(head.batch_key, "__retract_shift-early-fault__")
        # The rebuilt model trajectory is the clean N->L trajectory (2 steps),
        # bit-stable through the checkpoint JSON rounding.
        self.assertEqual(head.model_state.step, 2)
        self.assertEqual(head.model_state.weights, ref_head.model_state.weights)
        self.assertEqual(head.model_state.bias, ref_head.model_state.bias)

        # The ledger is the surviving canonical leaf set: only the early shift
        # portion is gone (24 lots, exact quantized totals).
        self.assertEqual(head.active_lot_count, expected_ledger.active_lot_count)
        self.assertEqual(head.active_lot_count, 24)
        self.assertEqual(head.total_energy_kj, str(expected_ledger.total_energy_kj))
        self.assertEqual(head.total_flow_nm3, str(expected_ledger.total_flow_nm3))
        self.assertEqual(head.weighted_lhv_kj_nm3, str(expected_ledger.weighted_lhv_kj_nm3))
        self.assertIsNotNone(report.rebuilt_ledger)
        rebuilt_keys = set(report.rebuilt_ledger.lot_keys)
        self.assertEqual(len(report.rebuilt_ledger.lot_keys), 24)
        self.assertFalse(any(key.startswith("GF-") and ":EARLY-" in key for key in rebuilt_keys))
        self.assertTrue(any(":NORMAL-" in key for key in rebuilt_keys))
        self.assertTrue(any(":LATE-" in key for key in rebuilt_keys))

        self.assertEqual(self.pipe.db.get_batch_record("shift-early-fault").status, "retracted")
        self.assertEqual(self.pipe.db.get_batch_record("shift-normal").status, "committed")
        self.assertEqual(self.pipe.db.get_batch_record("shift-late").status, "committed")

        ref_pipe.close()

    def test_subsequent_late_retraction_never_resurrects_early_batch(self) -> None:
        w_normal = self._gate_weights(self.normal)
        expected_normal_ledger = self._cumulative_ledger([(self.normal, w_normal, 4)])
        ref_pipe, ref_normal_head = self._reference_pipeline(
            [("ref-normal-only", self.normal, self.p_normal, 4)]
        )

        first = self.pipe.retract_batch("shift-early-fault", reason="early_fault")
        self.assertEqual(first.strategy, "recompute")

        second = self.pipe.retract_batch("shift-late", reason="late_shift_recheck")
        self.assertEqual(second.strategy, "recompute")
        self.assertEqual(second.new_policy_version, 3)
        self.assertEqual(second.new_checkpoint_version, 5)
        self._assert_single_active_head(self.pipe, 5)

        head = self.pipe.db.get_latest_version()
        self.assertEqual(head.batch_key, "__retract_shift-late__")
        # Exactly the clean normal-only trajectory: the voided early batch must
        # not reappear inside the restored model state.
        self.assertEqual(head.model_state.step, 1)
        self.assertEqual(head.model_state.weights, ref_normal_head.model_state.weights)
        self.assertEqual(head.model_state.bias, ref_normal_head.model_state.bias)
        self.assertEqual(head.total_energy_kj, str(expected_normal_ledger.total_energy_kj))
        self.assertEqual(head.total_flow_nm3, str(expected_normal_ledger.total_flow_nm3))
        self.assertEqual(head.active_lot_count, 12)

        # The originally committed contaminated v2 state (N built on E's step)
        # is distinct from the corrected clean trajectory.
        self.assertNotEqual(head.model_state.weights, self.r_normal.version_row.model_state.weights)

        # Both voided batches stay void; no retracted/old row is read active.
        self.assertEqual(self.pipe.db.get_batch_record("shift-early-fault").status, "retracted")
        self.assertEqual(self.pipe.db.get_batch_record("shift-late").status, "retracted")
        self.assertEqual(self.pipe.db.get_batch_record("shift-normal").status, "committed")
        active_keys = [row.batch_key for row in self.pipe.db.get_active_versions()]
        self.assertEqual(active_keys, ["__retract_shift-late__"])

        # Operational continuity: a fresh commit after the corrected rebuild
        # chains from the clean head under the advanced policy epoch.
        after = unique_shift_lots(
            self.probe, prefix="AFTER", count=6, seed=404, base_ts=1733706000
        )
        next_commit = self.pipe.commit_micro_batches(
            "shift-after", after, shift_policy(after), micro_batch_size=3
        )
        self.assertEqual(next_commit.version_row.version, 6)
        self.assertEqual(next_commit.version_row.policy_version, 3)
        self.assertEqual(next_commit.version_row.model_state.step, 2)
        self._assert_single_active_head(self.pipe, 6)
        status = self.pipe.current_status()
        self.assertEqual(status["latest_version"]["version"], 6)
        self.assertEqual(status["active_policy_version"], 3)

        ref_pipe.close()

    def test_retract_last_batch_uses_exact_parent_snapshot(self) -> None:
        # Fresh two-shift chain where the target is the last native head: the
        # historical O(1) parent-snapshot contract must keep working.
        pipe = GasifierCalorPipeline(db_path=":memory:")
        try:
            a = unique_shift_lots(self.probe, prefix="A", count=8, seed=11, base_ts=1733710000)
            b = unique_shift_lots(self.probe, prefix="B", count=8, seed=22, base_ts=1733712000)
            ra = pipe.commit_micro_batches("shift-a", a, shift_policy(a), micro_batch_size=3)
            pipe.commit_micro_batches("shift-b", b, shift_policy(b), micro_batch_size=3)

            report = pipe.retract_batch("shift-b", reason="last_late")
            self.assertEqual(report.strategy, "snapshot")
            self.assertEqual(report.new_policy_version, 2)
            self.assertEqual(
                report.restored_model_state.weights, ra.version_row.model_state.weights
            )
            head = pipe.db.get_latest_version()
            self.assertEqual(head.version, report.new_checkpoint_version)
            self.assertEqual(head.total_energy_kj, ra.version_row.total_energy_kj)
            self.assertEqual(head.model_state.weights, ra.version_row.model_state.weights)
            self._assert_single_active_head(pipe, report.new_checkpoint_version)
        finally:
            pipe.close()

    def test_force_cascade_voids_entire_suffix_and_restores_pre_target(self) -> None:
        pipe = GasifierCalorPipeline(db_path=":memory:")
        try:
            shifts = []
            for idx, seed in enumerate((1, 2, 3, 4)):
                lots = unique_shift_lots(
                    self.probe, prefix=f"C{idx}", count=6, seed=100 + seed,
                    base_ts=1733720000 + idx * 4000,
                )
                shifts.append(lots)
                pipe.commit_micro_batches(
                    f"shift-c{idx+1}", lots, shift_policy(lots), micro_batch_size=3
                )
            r1 = pipe.db.get_version(1)
            assert r1 is not None

            report = pipe.retract_batch("shift-c2", reason="cascade_test", strategy="cascade")
            self.assertEqual(report.strategy, "cascade")
            self.assertEqual(
                report.invalidated_batch_keys,
                ("shift-c2", "shift-c3", "shift-c4"),
            )
            self.assertEqual(pipe.db.get_batch_record("shift-c1").status, "committed")
            for key in ("shift-c2", "shift-c3", "shift-c4"):
                rec = pipe.db.get_batch_record(key)
                assert rec is not None
                self.assertEqual(rec.status, "retracted")
            self.assertIn("cascade_void_from:shift-c2", pipe.db.get_batch_record("shift-c3").retract_reason)
            self.assertIn("cascade_void_from:shift-c2", pipe.db.get_batch_record("shift-c4").retract_reason)

            head = pipe.db.get_latest_version()
            self.assertEqual(head.batch_key, "__cascade_shift-c2__")
            self.assertEqual(head.model_state.weights, r1.model_state.weights)
            self.assertEqual(head.total_energy_kj, r1.total_energy_kj)
            self._assert_single_active_head(pipe, head.version)

            with self.assertRaises(ValueError):
                pipe.retract_batch("shift-c3", reason="double_void")
        finally:
            pipe.close()

    def test_auto_adjudicates_cascade_when_replay_scope_exceeds_budget(self) -> None:
        policy = RetractionPolicy(max_recompute_lots=1, max_recompute_batches=1)
        report = self.pipe.retract_batch(
            "shift-early-fault", reason="huge_scope", retraction_policy=policy
        )
        self.assertEqual(report.strategy, "cascade")
        for key in ("shift-early-fault", "shift-normal", "shift-late"):
            self.assertEqual(self.pipe.db.get_batch_record(key).status, "retracted")
        head = self.pipe.db.get_latest_version()
        self.assertEqual(head.batch_key, "__cascade_shift-early-fault__")
        self.assertEqual(head.active_lot_count, 0)
        self.assertEqual(head.model_state.step, 0)
        self._assert_single_active_head(self.pipe, head.version)

    def test_explicit_recompute_overrides_budget(self) -> None:
        policy = RetractionPolicy(max_recompute_lots=1, max_recompute_batches=1)
        report = self.pipe.retract_batch(
            "shift-early-fault", reason="force_precise",
            strategy="recompute", retraction_policy=policy,
        )
        self.assertEqual(report.strategy, "recompute")
        self.assertEqual(report.rebuilt_ledger.active_lot_count, 24)
        self._assert_single_active_head(self.pipe, report.new_checkpoint_version)

    def test_unknown_strategy_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.pipe.retract_batch("shift-early-fault", strategy="magic")

    def test_bulk_retraction_rebuilds_survivors_in_one_transaction(self) -> None:
        ref_pipe, ref_head = self._reference_pipeline(
            [("ref-normal-only", self.normal, self.p_normal, 4)]
        )
        try:
            report = self.pipe.retract_batches(
                ["shift-early-fault", "shift-late"], reason="bulk_removal"
            )
            self.assertEqual(report.strategy, "recompute")
            self.assertEqual(report.retracted_batch_keys, ("shift-early-fault", "shift-late"))
            self.assertEqual(report.new_policy_version, 2)
            self.assertEqual(
                self.pipe.db.get_batch_record("shift-early-fault").status, "retracted"
            )
            self.assertEqual(self.pipe.db.get_batch_record("shift-late").status, "retracted")
            self.assertEqual(self.pipe.db.get_batch_record("shift-normal").status, "committed")
            head = self.pipe.db.get_latest_version()
            self.assertEqual(head.model_state.weights, ref_head.model_state.weights)
            self._assert_single_active_head(self.pipe, report.new_checkpoint_version)

            with self.assertRaises(ValueError):
                self.pipe.retract_batches([], reason="empty")
        finally:
            ref_pipe.close()

    def test_recompute_survives_process_reopen_with_persisted_sources(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "retract_reopen.sqlite3")
            pipe1 = GasifierCalorPipeline(db_path=db_file)
            try:
                pipe1.commit_micro_batches("reopen-early", self.early, self.p_early, micro_batch_size=4)
                pipe1.commit_micro_batches("reopen-normal", self.normal, self.p_normal, micro_batch_size=4)
            finally:
                pipe1.close()

            pipe2 = GasifierCalorPipeline(db_path=db_file)
            try:
                report = pipe2.retract_batch("reopen-early", reason="after_restart")
                self.assertEqual(report.strategy, "recompute")
                head = pipe2.db.get_latest_version()
                self.assertEqual(head.active_lot_count, 12)
                self.assertEqual(head.model_state.step, 1)
                ref_pipe, ref_head = self._reference_pipeline(
                    [("reopen-normal-ref", self.normal, self.p_normal, 4)]
                )
                try:
                    self.assertEqual(head.model_state.weights, ref_head.model_state.weights)
                finally:
                    ref_pipe.close()
            finally:
                pipe2.close()


class TestRetractionHttpApi(unittest.TestCase):
    def test_retract_strategy_and_bulk_routes(self) -> None:
        probe = CalorReplayProbeService()
        pipe = GasifierCalorPipeline(db_path=":memory:")
        router = GasifierApiRouter(pipe)
        try:
            routes = router.dispatch("GET", "/routes")[1]["routes"]
            paths = {item["path"] for item in routes}
            self.assertIn("/api/v1/gasifier/retract-bulk", paths)

            shifts = []
            for idx, seed in enumerate((11, 22, 33)):
                lots = unique_shift_lots(
                    probe, prefix=f"H{idx}", count=6, seed=seed, base_ts=1733730000 + idx * 4000
                )
                shifts.append(lots)
                body = {
                    "batch_key": f"http-shift-{idx+1}",
                    "window_start_ts": shift_policy(lots).window_start_ts,
                    "window_cutoff_ts": shift_policy(lots).window_cutoff_ts,
                    "lots": [lot.to_dict() for lot in lots],
                    "micro_batch_size": 3,
                }
                code, committed = router.dispatch("POST", "/api/v1/gasifier/commit", body)
                self.assertEqual(code, 200, committed)

            code, retracted = router.dispatch(
                "POST",
                "/api/v1/gasifier/retract",
                {"batch_key": "http-shift-1", "reason": "api_early", "strategy": "recompute"},
            )
            self.assertEqual(code, 200, retracted)
            self.assertEqual(retracted["strategy"], "recompute")
            self.assertEqual(retracted["impact_scope"]["downstream_batch_count"], 2)
            self.assertEqual(retracted["new_policy_version"], 2)

            code_bad, err = router.dispatch(
                "POST",
                "/api/v1/gasifier/retract",
                {"batch_key": "http-shift-2", "strategy": "nope"},
            )
            self.assertEqual(code_bad, 400)
            self.assertEqual(err["code"], "ValueError")

            code_bulk, bulk = router.dispatch(
                "POST",
                "/api/v1/gasifier/retract-bulk",
                {"batch_keys": ["http-shift-2", "http-shift-3"], "reason": "api_bulk"},
            )
            self.assertEqual(code_bulk, 200, bulk)
            self.assertEqual(bulk["strategy"], "recompute")
            self.assertEqual(set(bulk["retracted_batch_keys"]), {"http-shift-2", "http-shift-3"})

            code_versions, versions = router.dispatch("GET", "/api/v1/gasifier/versions")
            self.assertEqual(code_versions, 200)
            active = [v for v in versions["versions"] if v["status"] == "active"]
            self.assertEqual(len(active), 1)
        finally:
            pipe.close()


class TestMassiveBatchRetractionScale(unittest.TestCase):
    def _light_request(self, db: GasifierCkptDbService, index: int):
        from biomass_tar_calor.catalyst_step_acc.contracts import CalorificModelState
        from biomass_tar_calor.gasifier_ckpt_db.contracts import CommitBatchRequest
        from biomass_tar_calor.slag_outlier_gate.contracts import SlagAuditBatch
        from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord

        lots = [
            SyngasLotRecord(
                lot_id=f"mass-{index}-a", reactor_id="GF-A1", observed_ts=1733800000 + index * 10,
                co_frac=21.5, h2_frac=16.5, ch4_frac=3.4, bed_temp_c=848.0,
                tar_load_g_nm3=1.6, lhv_kj_nm3=5520.0, flow_nm3_h=150.0,
            ),
            SyngasLotRecord(
                lot_id=f"mass-{index}-b", reactor_id="GF-B2", observed_ts=1733800100 + index * 10,
                co_frac=22.0, h2_frac=17.0, ch4_frac=3.6, bed_temp_c=852.0,
                tar_load_g_nm3=1.4, lhv_kj_nm3=5610.0, flow_nm3_h=155.0,
            ),
        ]
        ledger = ReactorShardSumService().reduce_lots(lots)
        audit = SlagAuditBatch(
            policy_version=1, decisions=(), quarantined_reactors=(),
            attenuated_reactors=(), weight_map={},
        )
        state = CalorificModelState(
            step=index + 1, policy_version=1, weights=(0.15, 0.12, 0.08, 0.05), bias=1.0
        )
        return CommitBatchRequest(
            batch_key=f"mass-batch-{index:05d}",
            payload_digest=f"dig-{index}",
            expected_version=index,
            policy_version=1,
            ledger=ledger,
            model_state=state,
            slag_audit=audit,
        )

    def test_thousands_of_batches_cascade_retract_is_fast_and_memory_bounded(self) -> None:
        db = GasifierCkptDbService(":memory:")
        batch_count = 1200
        try:
            for index in range(batch_count):
                db.commit_batch(self._light_request(db, index))
            self.assertEqual(db.get_latest_version().version, batch_count)

            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            import time

            t0 = time.perf_counter()
            report = db.retract_reactor_batch("mass-batch-00000", reason="massive_early_fault")
            elapsed_s = time.perf_counter() - t0
            _current, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()

            self.assertEqual(report.strategy, "cascade")
            self.assertEqual(len(report.invalidated_batch_keys), batch_count)
            retracted = db._conn.execute(
                "SELECT COUNT(*) AS c FROM reactor_batches WHERE status='retracted'"
            ).fetchone()["c"]
            self.assertEqual(retracted, batch_count)
            active_count = db._conn.execute(
                "SELECT COUNT(*) AS c FROM gasifier_versions WHERE status='active'"
            ).fetchone()["c"]
            self.assertEqual(active_count, 1)

            # Generous guards against regressions; the set-based path must not
            # load lot payloads or build per-batch Python trajectory state.
            self.assertLess(elapsed_s, 20.0, f"cascade retract took {elapsed_s:.2f}s")
            self.assertLess(peak_bytes, 120 * 1024 * 1024, f"peak memory {peak_bytes} bytes")
        finally:
            db.close()

    def test_recompute_retract_memory_scales_linearly_with_surviving_lots(self) -> None:
        probe = CalorReplayProbeService()
        peaks = []
        for count in (96, 384):
            pipe = GasifierCalorPipeline(db_path=":memory:")
            try:
                early = unique_shift_lots(
                    probe, prefix=f"SCALE-E{count}", count=count, seed=count,
                    base_ts=1733900000,
                )
                late = unique_shift_lots(
                    probe, prefix=f"SCALE-L{count}", count=count, seed=count + 1,
                    base_ts=1733901000,
                )
                pipe.commit_micro_batches(
                    f"scale-early-{count}", early, shift_policy(early), micro_batch_size=8
                )
                pipe.commit_micro_batches(
                    f"scale-late-{count}", late, shift_policy(late), micro_batch_size=8
                )

                was_tracing = tracemalloc.is_tracing()
                if not was_tracing:
                    tracemalloc.start()
                tracemalloc.reset_peak()
                report = pipe.retract_batch(f"scale-early-{count}", reason="scale_probe")
                _current, peak_bytes = tracemalloc.get_traced_memory()
                if not was_tracing:
                    tracemalloc.stop()
                self.assertEqual(report.strategy, "recompute")
                peaks.append((count, peak_bytes))
            finally:
                pipe.close()

        small_per_lot = peaks[0][1] / max(peaks[0][0], 1)
        large_per_lot = peaks[1][1] / max(peaks[1][0], 1)
        ratio = large_per_lot / max(small_per_lot, 1.0)
        self.assertLessEqual(ratio, 3.0, f"memory per surviving lot regressed: {peaks} ratio={ratio:.2f}")


class TestRetractionReplayConfigurations(unittest.TestCase):
    def test_custom_acc_config_and_slag_weights_replay_exactly(self) -> None:
        from biomass_tar_calor.catalyst_step_acc.contracts import AccumulatorConfig
        from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord

        custom_acc = AccumulatorConfig(
            base_learning_rate=0.05,
            catalyst_aging_decay=0.1,
            weight_decay=2e-4,
            max_grad_norm=1.0,
        )
        probe = CalorReplayProbeService()
        pipe = GasifierCalorPipeline(db_path=":memory:", acc_config=custom_acc)
        ref = GasifierCalorPipeline(db_path=":memory:", acc_config=custom_acc)
        try:
            slag_lot = SyngasLotRecord(
                lot_id="SLAG-D4-001", reactor_id="GF-D4", observed_ts=1733750000,
                co_frac=14.0, h2_frac=10.0, ch4_frac=1.9, bed_temp_c=690.0,
                tar_load_g_nm3=23.0, lhv_kj_nm3=3500.0, flow_nm3_h=110.0,
            )
            early = unique_shift_lots(
                probe, prefix="CE", count=8, seed=701, base_ts=1733740000
            ) + [slag_lot]
            normal = unique_shift_lots(
                probe, prefix="CN", count=8, seed=702, base_ts=1733742000
            )
            p_early = shift_policy(early)
            p_normal = shift_policy(normal)

            pipe.commit_micro_batches("cfg-early", early, p_early, micro_batch_size=4)
            pipe.commit_micro_batches("cfg-normal", normal, p_normal, micro_batch_size=4)
            ref.commit_micro_batches("cfg-ref-normal", normal, p_normal, micro_batch_size=4)
            ref_head = ref.db.get_latest_version()

            report = pipe.retract_batch("cfg-early", reason="custom_config_check")
            self.assertEqual(report.strategy, "recompute")
            head = pipe.db.get_latest_version()
            self.assertEqual(head.model_state.weights, ref_head.model_state.weights)
            self.assertEqual(head.model_state.bias, ref_head.model_state.bias)
            self.assertEqual(head.model_state.step, 1)
            self.assertEqual(len(pipe.db.get_active_versions()), 1)

            # Slag holds re-materialized for the rebuilt head come only from the
            # surviving shift's persisted decisions.
            row = pipe.db._conn.execute(
                "SELECT slag_decisions_json FROM batch_replay_sources WHERE batch_key=?",
                ("cfg-normal",),
            ).fetchone()
            expected_holds = [
                d for d in json.loads(row["slag_decisions_json"])
                if d["quarantined"] or d["attenuation_weight"] < 1.0
            ]
            rebuilt_holds = pipe.db.list_slag_holds(version=head.version)
            self.assertEqual(len(rebuilt_holds), len(expected_holds))
        finally:
            pipe.close()
            ref.close()


if __name__ == "__main__":
    unittest.main()
