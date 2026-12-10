from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Sequence

from biomass_tar_calor.calor_replay_probe.service import CalorReplayProbeService
from biomass_tar_calor.http_api import build_http_server
from biomass_tar_calor.pipeline import GasifierCalorPipeline
from biomass_tar_calor.syngas_lot_reader.contracts import WindowPolicy
from biomass_tar_calor.syngas_lot_reader.service import SyngasLotReaderService


def _default_sample_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "sample_data" / "straw_pellet_run.json"
    return candidate if candidate.is_file() else None


def run_demo_payload(sample_file: str | None = None) -> dict[str, Any]:
    reader = SyngasLotReaderService()
    probe = CalorReplayProbeService()
    path = Path(sample_file) if sample_file else _default_sample_path()
    if path is not None and path.is_file():
        policy, lots, meta = reader.load_run_file(path)
        run_id = str(meta["run_id"])
    else:
        lots = probe.generate_synthetic_lots(24, seed=9810)
        policy = WindowPolicy(
            window_start_ts=lots[0].observed_ts,
            window_cutoff_ts=lots[-1].observed_ts,
        )
        run_id = "synthetic-demo-run"

    pipeline = GasifierCalorPipeline(db_path=":memory:")
    try:
        commit = pipeline.commit_micro_batches(
            batch_key=f"demo-{run_id}",
            raw_lots=lots,
            window_policy=policy,
            micro_batch_size=3,
        )
        parity = probe.run_parity_probe(lots, policy)
        return {
            "command": "demo",
            "run_id": run_id,
            "commit": commit.to_dict(),
            "parity_all_invariant": parity.all_invariant,
            "parity_max_weight_abs_diff": parity.max_weight_abs_diff,
        }
    finally:
        pipeline.close()


def run_bench_payload(items: int = 180, batches: int = 5) -> dict[str, Any]:
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive integers")
    probe = CalorReplayProbeService()
    pipeline = GasifierCalorPipeline(db_path=":memory:")
    latencies_ms: list[float] = []
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    t_start = time.perf_counter()
    try:
        for idx in range(batches):
            lots = probe.generate_synthetic_lots(items, seed=100 + idx, base_ts=1733700000 + idx * 10000)
            policy = WindowPolicy(
                window_start_ts=lots[0].observed_ts,
                window_cutoff_ts=lots[-1].observed_ts + 5,
            )
            b0 = time.perf_counter()
            pipeline.commit_micro_batches(
                batch_key=f"bench-b{idx:03d}",
                raw_lots=lots,
                window_policy=policy,
                micro_batch_size=8,
            )
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
    finally:
        total_sec = max(time.perf_counter() - t_start, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        pipeline.close()

    ordered_lat = sorted(latencies_ms)
    p95_idx = min(len(ordered_lat) - 1, int(0.95 * (len(ordered_lat) - 1) + 0.9999))
    total_lots = items * batches
    return {
        "command": "bench",
        "items_per_batch": items,
        "batches": batches,
        "total_lots": total_lots,
        "total_elapsed_ms": round(total_sec * 1000.0, 3),
        "throughput_lots_per_sec": round(total_lots / total_sec, 2),
        "p95_ms": round(ordered_lat[p95_idx], 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def run_fault_replay_payload(items: int = 36) -> dict[str, Any]:
    probe = CalorReplayProbeService()
    lots = probe.generate_synthetic_lots(items, seed=9810)
    policy = WindowPolicy(
        window_start_ts=lots[0].observed_ts,
        window_cutoff_ts=lots[-1].observed_ts,
    )
    fault_report = probe.run_fault_replay(lots, policy)
    mem_report = probe.run_memory_probe(sizes=(40, 120, 240))
    return {
        "command": "fault-replay",
        "fault_replay": fault_report.to_dict(),
        "memory_probe": mem_report.to_dict(),
        "all_passed": fault_report.all_passed and mem_report.linear_scaling_ok,
    }


def run_retract_probe_payload(items: int = 12) -> dict[str, Any]:
    """Replay the early-fault / normal / late-shift retraction incident.

    Verifies that retracting the early faulty shift precisely rebuilds the
    later shifts' trajectories and the surviving ledger, that a subsequent
    late-shift retraction never resurrects the voided early batch, that voided
    rows never read as active, and that explicit cascade void handles a suffix.
    """
    probe = CalorReplayProbeService()

    def shift(prefix: str, seed: int, base_ts: int):
        return [
            dataclasses.replace(lot, lot_id=f"{prefix}-{lot.lot_id}")
            for lot in probe.generate_synthetic_lots(items, seed=seed, base_ts=base_ts)
        ]

    def policy(lots) -> WindowPolicy:
        return WindowPolicy(
            window_start_ts=lots[0].observed_ts - 10,
            window_cutoff_ts=lots[-1].observed_ts + 10,
        )

    early = shift("EARLY", 101, 1733700000)
    normal = shift("NORMAL", 202, 1733702000)
    late = shift("LATE", 303, 1733704000)

    checks: dict[str, bool] = {}
    pipeline = GasifierCalorPipeline(db_path=":memory:")
    try:
        pipeline.commit_micro_batches("shift-early-fault", early, policy(early), micro_batch_size=4)
        pipeline.commit_micro_batches("shift-normal", normal, policy(normal), micro_batch_size=4)
        pipeline.commit_micro_batches("shift-late", late, policy(late), micro_batch_size=4)

        ref_nl = GasifierCalorPipeline(db_path=":memory:")
        ref_n = GasifierCalorPipeline(db_path=":memory:")
        try:
            ref_nl.commit_micro_batches("ref-normal", normal, policy(normal), micro_batch_size=4)
            ref_nl.commit_micro_batches("ref-late", late, policy(late), micro_batch_size=4)
            ref_n.commit_micro_batches("ref-normal-only", normal, policy(normal), micro_batch_size=4)
            nl_head = ref_nl.db.get_latest_version()
            n_head = ref_n.db.get_latest_version()
        finally:
            ref_nl.close()
            ref_n.close()

        first = pipeline.retract_batch("shift-early-fault", reason="early_analyzer_fault")
        head_after_early = pipeline.db.get_latest_version()
        checks["early_uses_recompute"] = first.strategy == "recompute"
        checks["early_head_matches_normal_late_trajectory"] = (
            head_after_early.model_state.weights == nl_head.model_state.weights
            and head_after_early.model_state.bias == nl_head.model_state.bias
        )
        checks["early_ledger_keeps_only_surviving_shifts"] = (
            head_after_early.active_lot_count == 2 * items
        )
        checks["single_active_after_early"] = len(pipeline.db.get_active_versions()) == 1

        second = pipeline.retract_batch("shift-late", reason="late_shift_recheck")
        head_after_late = pipeline.db.get_latest_version()
        checks["late_uses_recompute"] = second.strategy == "recompute"
        checks["late_head_matches_normal_only_trajectory"] = (
            head_after_late.model_state.weights == n_head.model_state.weights
            and head_after_late.model_state.bias == n_head.model_state.bias
        )
        checks["early_batch_stays_retracted"] = (
            pipeline.db.get_batch_record("shift-early-fault").status == "retracted"
        )
        checks["single_active_after_late"] = len(pipeline.db.get_active_versions()) == 1
        checks["old_versions_not_active"] = all(
            row.status != "active"
            for row in pipeline.db.list_versions(limit=1000)
            if row.version != head_after_late.version
        )
    finally:
        pipeline.close()

    cascade_detail: dict[str, Any] = {}
    cascade_pipe = GasifierCalorPipeline(db_path=":memory:")
    try:
        for idx in range(4):
            lots = shift(f"CAS{idx}", 100 + idx, 1733720000 + idx * 4000)
            cascade_pipe.commit_micro_batches(
                f"cascade-shift-{idx + 1}", lots, policy(lots), micro_batch_size=3
            )
        cascade_report = cascade_pipe.retract_batch(
            "cascade-shift-2", reason="cascade_probe", strategy="cascade"
        )
        statuses = {
            key: cascade_pipe.db.get_batch_record(key).status
            for key in (
                "cascade-shift-1",
                "cascade-shift-2",
                "cascade-shift-3",
                "cascade-shift-4",
            )
        }
        checks["cascade_voids_affected_suffix"] = (
            cascade_report.strategy == "cascade"
            and statuses["cascade-shift-1"] == "committed"
            and all(statuses[key] == "retracted" for key in ("cascade-shift-2", "cascade-shift-3", "cascade-shift-4"))
            and len(cascade_pipe.db.get_active_versions()) == 1
        )
        cascade_detail = cascade_report.to_dict()
    finally:
        cascade_pipe.close()

    return {
        "command": "retract-probe",
        "items_per_shift": items,
        "checks": checks,
        "cascade_report": cascade_detail,
        "all_passed": all(checks.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biomass_tar_calor",
        description="Biomass gasifier tar-cracking caloric micro-batch shard alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run sample gasifier shift alignment and diagnostics")
    p_demo.add_argument("--sample", default=None, help="Optional path to a run JSON file")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and peak memory")
    p_bench.add_argument("--items", type=int, default=180, help="Lots per batch")
    p_bench.add_argument("--batches", type=int, default=5, help="Number of sequential batches")

    p_fault = sub.add_parser("fault-replay", help="Verify batch parity, retraction, fencing, and memory scaling")
    p_fault.add_argument("--items", type=int, default=36, help="Synthetic lot count for replay")

    p_retract = sub.add_parser(
        "retract-probe",
        help="Replay the multi-shift early-fault retraction incident and verify trajectory rebuild",
    )
    p_retract.add_argument("--items", type=int, default=12, help="Lots per synthetic shift")

    p_serve = sub.add_parser("serve", help="Start HTTP API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("BIOMASS_CALOR_DB", ":memory:"),
        help="SQLite checkpoint path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo_payload(sample_file=args.sample), ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        print(json.dumps(run_bench_payload(items=args.items, batches=args.batches), ensure_ascii=False, indent=2))
        return 0

    if args.command == "fault-replay":
        payload = run_fault_replay_payload(items=args.items)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["all_passed"] else 1

    if args.command == "retract-probe":
        payload = run_retract_probe_payload(items=args.items)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["all_passed"] else 1

    if args.command == "serve":
        pipeline = GasifierCalorPipeline(db_path=args.db)
        server = build_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
