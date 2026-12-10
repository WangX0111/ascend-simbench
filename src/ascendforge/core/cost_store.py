"""SQLite-backed OpCostStore with source priority, experiment branching, and calibration."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from ascendforge.core.schema import CostSource, OpCostEntry


class OpCostStore:
    """Stores and resolves operator execution costs across experiments and data sources."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS op_costs (
                    signature_key TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    op_id TEXT NOT NULL,
                    op_type TEXT NOT NULL,
                    soc_version TEXT NOT NULL,
                    source TEXT NOT NULL,
                    duration_us REAL NOT NULL,
                    aic_time_us REAL DEFAULT 0.0,
                    aiv_time_us REAL DEFAULT 0.0,
                    mte2_ratio REAL DEFAULT 0.0,
                    mte3_ratio REAL DEFAULT 0.0,
                    vec_ratio REAL DEFAULT 0.0,
                    cube_ratio REAL DEFAULT 0.0,
                    scalar_ratio REAL DEFAULT 0.0,
                    achieved_tflops REAL DEFAULT 0.0,
                    achieved_hbm_bw_gbps REAL DEFAULT 0.0,
                    ub_peak_kb REAL DEFAULT 0.0,
                    core_imbalance_ratio REAL DEFAULT 0.0,
                    calibration_factor REAL DEFAULT 1.0,
                    notes TEXT DEFAULT '',
                    metadata_json TEXT DEFAULT '{}',
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (signature_key, experiment_id, source)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    workload_path TEXT NOT NULL,
                    hardware_path TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS calibrations (
                    soc_version TEXT NOT NULL,
                    op_type TEXT NOT NULL,
                    calibration_factor REAL NOT NULL,
                    host_launch_overhead_us REAL DEFAULT 0.0,
                    sample_count INTEGER DEFAULT 1,
                    mape_before REAL DEFAULT 0.0,
                    mape_after REAL DEFAULT 0.0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (soc_version, op_type)
                )
                """
            )

    def upsert_cost(self, entry: OpCostEntry) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO op_costs (
                    signature_key, experiment_id, op_id, op_type, soc_version, source,
                    duration_us, aic_time_us, aiv_time_us, mte2_ratio, mte3_ratio,
                    vec_ratio, cube_ratio, scalar_ratio, achieved_tflops,
                    achieved_hbm_bw_gbps, ub_peak_kb, core_imbalance_ratio,
                    calibration_factor, notes, metadata_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(signature_key, experiment_id, source) DO UPDATE SET
                    op_id=excluded.op_id,
                    duration_us=excluded.duration_us,
                    aic_time_us=excluded.aic_time_us,
                    aiv_time_us=excluded.aiv_time_us,
                    mte2_ratio=excluded.mte2_ratio,
                    mte3_ratio=excluded.mte3_ratio,
                    vec_ratio=excluded.vec_ratio,
                    cube_ratio=excluded.cube_ratio,
                    scalar_ratio=excluded.scalar_ratio,
                    achieved_tflops=excluded.achieved_tflops,
                    achieved_hbm_bw_gbps=excluded.achieved_hbm_bw_gbps,
                    ub_peak_kb=excluded.ub_peak_kb,
                    core_imbalance_ratio=excluded.core_imbalance_ratio,
                    calibration_factor=excluded.calibration_factor,
                    notes=excluded.notes,
                    metadata_json=excluded.metadata_json,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (
                    entry.signature_key,
                    entry.experiment_id,
                    entry.op_id,
                    entry.op_type,
                    entry.soc_version,
                    entry.source,
                    entry.duration_us,
                    entry.aic_time_us,
                    entry.aiv_time_us,
                    entry.mte2_ratio,
                    entry.mte3_ratio,
                    entry.vec_ratio,
                    entry.cube_ratio,
                    entry.scalar_ratio,
                    entry.achieved_tflops,
                    entry.achieved_hbm_bw_gbps,
                    entry.ub_peak_kb,
                    entry.core_imbalance_ratio,
                    entry.calibration_factor,
                    entry.notes,
                    json.dumps(entry.metadata, ensure_ascii=False),
                ),
            )

    def replace_op_cost(self, entry: OpCostEntry) -> None:
        """Replace all prior cost entries for this operator inside the target experiment branch."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM op_costs WHERE (signature_key = ? OR op_id = ?) AND experiment_id = ?",
                (entry.signature_key, entry.op_id, entry.experiment_id),
            )
        self.upsert_cost(entry)

    def _row_to_entry(self, row: sqlite3.Row) -> OpCostEntry:
        return OpCostEntry(
            signature_key=row["signature_key"],
            op_id=row["op_id"],
            op_type=row["op_type"],
            soc_version=row["soc_version"],
            source=row["source"],
            duration_us=row["duration_us"],
            aic_time_us=row["aic_time_us"],
            aiv_time_us=row["aiv_time_us"],
            mte2_ratio=row["mte2_ratio"],
            mte3_ratio=row["mte3_ratio"],
            vec_ratio=row["vec_ratio"],
            cube_ratio=row["cube_ratio"],
            scalar_ratio=row["scalar_ratio"],
            achieved_tflops=row["achieved_tflops"],
            achieved_hbm_bw_gbps=row["achieved_hbm_bw_gbps"],
            ub_peak_kb=row["ub_peak_kb"],
            core_imbalance_ratio=row["core_imbalance_ratio"],
            calibration_factor=row["calibration_factor"],
            experiment_id=row["experiment_id"],
            notes=row["notes"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    def resolve_cost(
        self,
        signature_key: str,
        experiment_id: str = "baseline",
        fallback_experiment_id: str = "baseline",
        op_id: str | None = None,
    ) -> OpCostEntry | None:
        """Resolve highest-priority cost entry for an operator in the target experiment."""
        candidates: list[OpCostEntry] = []
        with self._connect() as conn:
            for exp_id in dict.fromkeys([experiment_id, fallback_experiment_id]):
                rows = conn.execute(
                    "SELECT * FROM op_costs WHERE signature_key = ? AND experiment_id = ?",
                    (signature_key, exp_id),
                ).fetchall()
                if not rows and op_id:
                    rows = conn.execute(
                        "SELECT * FROM op_costs WHERE op_id = ? AND experiment_id = ?",
                        (op_id, exp_id),
                    ).fetchall()
                if rows:
                    candidates = [self._row_to_entry(r) for r in rows]
                    break

        if not candidates:
            return None

        # Prefer experiment-specific override first (handled above), then highest source priority
        candidates.sort(key=lambda item: item.source_priority, reverse=True)
        return candidates[0]

    def list_costs(self, experiment_id: str | None = None) -> list[OpCostEntry]:
        with self._connect() as conn:
            if experiment_id:
                rows = conn.execute(
                    "SELECT * FROM op_costs WHERE experiment_id = ? ORDER BY op_id",
                    (experiment_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM op_costs ORDER BY experiment_id, op_id").fetchall()
        return [self._row_to_entry(r) for r in rows]

    def clone_experiment_costs(self, source_exp: str, target_exp: str) -> int:
        entries = self.list_costs(source_exp)
        count = 0
        for entry in entries:
            entry.experiment_id = target_exp
            self.upsert_cost(entry)
            count += 1
        return count

    def save_experiment(
        self,
        experiment_id: str,
        workload_path: str,
        hardware_path: str,
        summary_dict: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (experiment_id, workload_path, hardware_path, summary_json, created_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(experiment_id) DO UPDATE SET
                    workload_path=excluded.workload_path,
                    hardware_path=excluded.hardware_path,
                    summary_json=excluded.summary_json,
                    created_at=CURRENT_TIMESTAMP
                """,
                (
                    experiment_id,
                    workload_path,
                    hardware_path,
                    json.dumps(summary_dict, ensure_ascii=False),
                ),
            )

    def load_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "experiment_id": row["experiment_id"],
            "workload_path": row["workload_path"],
            "hardware_path": row["hardware_path"],
            "summary": json.loads(row["summary_json"]),
            "created_at": row["created_at"],
        }

    def list_experiments(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT experiment_id, workload_path, hardware_path, created_at FROM experiments ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def save_calibration(
        self,
        soc_version: str,
        op_type: str,
        calibration_factor: float,
        host_launch_overhead_us: float = 0.0,
        sample_count: int = 1,
        mape_before: float = 0.0,
        mape_after: float = 0.0,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO calibrations (
                    soc_version, op_type, calibration_factor, host_launch_overhead_us,
                    sample_count, mape_before, mape_after, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(soc_version, op_type) DO UPDATE SET
                    calibration_factor=excluded.calibration_factor,
                    host_launch_overhead_us=excluded.host_launch_overhead_us,
                    sample_count=excluded.sample_count,
                    mape_before=excluded.mape_before,
                    mape_after=excluded.mape_after,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (
                    soc_version,
                    op_type,
                    calibration_factor,
                    host_launch_overhead_us,
                    sample_count,
                    mape_before,
                    mape_after,
                ),
            )

    def get_calibration_factor(self, soc_version: str, op_type: str) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT calibration_factor FROM calibrations WHERE soc_version = ? AND op_type = ?",
                (soc_version, op_type),
            ).fetchone()
            if row:
                return float(row["calibration_factor"])
            global_row = conn.execute(
                "SELECT calibration_factor FROM calibrations WHERE soc_version = ? AND op_type = '__GLOBAL__'",
                (soc_version,),
            ).fetchone()
            return float(global_row["calibration_factor"]) if global_row else 1.0

    def list_calibrations(self, soc_version: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if soc_version:
                rows = conn.execute(
                    "SELECT * FROM calibrations WHERE soc_version = ? ORDER BY op_type",
                    (soc_version,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM calibrations ORDER BY soc_version, op_type").fetchall()
        return [dict(r) for r in rows]
