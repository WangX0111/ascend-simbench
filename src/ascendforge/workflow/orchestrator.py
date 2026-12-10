"""End-to-end AscendForge Orchestrator: Macro Sim -> Diagnose -> Drill-Down -> Op Sim -> Feedback Diff -> Calibrate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ascendforge.adapters import (
    MsInsightAdapter,
    MsKLAdapter,
    MsKPPAdapter,
    MsModelingAdapter,
    MsOpGenAdapter,
    MsOpProfAdapter,
    MsQualityAdapter,
    SimAIAscendAdapter,
)
from ascendforge.core.cost_store import OpCostStore
from ascendforge.core.schema import (
    DiagnosisFinding,
    HardwareProfile,
    SimulationSummary,
    WorkloadOpSpec,
    WorkloadSpec,
)
from ascendforge.diagnosis.report import (
    render_diff_report,
    render_html_dashboard,
    render_markdown_report,
)
from ascendforge.diagnosis.roi_estimator import ROIEstimator
from ascendforge.diagnosis.rules import DiagnosisEngine
from ascendforge.simulator.calibration import CalibrationEngine
from ascendforge.simulator.stars_des import StarsDispatchSimulator


class AscendForgeOrchestrator:
    """Coordinates all AscendForge engines and adapters inside a workspace directory."""

    def __init__(self, workspace_dir: str | Path = ".ascendforge") -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.cost_store = OpCostStore(self.workspace_dir / "ascendforge.db")
        self.simulator = StarsDispatchSimulator(self.cost_store)
        self.roi_estimator = ROIEstimator(self.simulator)
        self.diagnosis_engine = DiagnosisEngine(self.roi_estimator)
        self.calibration_engine = CalibrationEngine(self.cost_store)

        # Tool adapters
        self.simai = SimAIAscendAdapter()
        self.msmodeling = MsModelingAdapter()
        self.mskpp = MsKPPAdapter()
        self.msopgen = MsOpGenAdapter()
        self.mskl = MsKLAdapter()
        self.msopprof = MsOpProfAdapter()
        self.quality = MsQualityAdapter()
        self.msinsight = MsInsightAdapter()

    def list_tool_capabilities(self) -> list[dict[str, Any]]:
        adapters = [
            self.simai,
            self.msmodeling,
            self.mskpp,
            self.msopgen,
            self.mskl,
            self.msopprof,
            self.quality,
            self.msinsight,
        ]
        return [a.capability().to_dict() for a in adapters]

    def run_macro_sim(
        self,
        workload_path: str | Path,
        hardware_path: str | Path,
        experiment_id: str = "baseline",
        fallback_experiment_id: str = "baseline",
        graph_mode: str | None = None,
        hccl_mode: str | None = None,
    ) -> dict[str, Any]:
        """Run full macro simulation (L1 adapter export + STARS/SQ-CQ DES + Diagnosis + Insight reports)."""
        workload = WorkloadSpec.from_file(workload_path)
        hw = HardwareProfile.from_file(hardware_path)

        if graph_mode:
            workload.graph_mode = graph_mode
        if hccl_mode:
            hw.hccl_expansion_mode = hccl_mode.upper()

        exp_dir = self.workspace_dir / "experiments" / experiment_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        trace_path = exp_dir / "trace_view.json"

        summary = self.simulator.simulate(
            workload=workload,
            hw=hw,
            experiment_id=experiment_id,
            fallback_experiment_id=fallback_experiment_id,
            trace_output_path=trace_path,
        )

        # Export L1 simulator artifacts (SimAI-Ascend for training, msmodeling for inference)
        l1_artifacts: dict[str, Any] = {}
        if workload.mode.lower() == "training":
            l1_artifacts["simai_ascend"] = self.simai.run_or_export(
                workload, hw, exp_dir / "simai_ascend", self.cost_store, experiment_id
            )
        else:
            exported = self.msmodeling.export_config(
                workload, hw, exp_dir / "msmodeling", self.cost_store, experiment_id
            )
            l1_artifacts["msmodeling"] = {k: str(v) for k, v in exported.items()}

        findings = self.diagnosis_engine.diagnose(workload, hw, summary)
        md_path = render_markdown_report(summary, findings, exp_dir / f"report_{experiment_id}.md")
        html_path = render_html_dashboard(summary, findings, exp_dir / f"dashboard_{experiment_id}.html")
        insight_bundle = self.msinsight.package_bundle(
            exp_dir / "msinsight_bundle",
            experiment_id,
            trace_path,
            extra_artifacts={"markdown_report": str(md_path), "html_dashboard": str(html_path)},
        )

        summary_dict = summary.to_dict(include_tasks=True)
        summary_dict["findings"] = [f.to_dict() for f in findings]
        summary_dict["reports"] = {
            "markdown": str(md_path),
            "html": str(html_path),
            "trace_view_json": str(trace_path),
            "msinsight_manifest": insight_bundle["manifest_path"],
        }
        summary_dict["l1_artifacts"] = l1_artifacts
        summary_dict["overrides"] = {"graph_mode": workload.graph_mode, "hccl_mode": hw.hccl_expansion_mode}

        self.cost_store.save_experiment(
            experiment_id=experiment_id,
            workload_path=str(Path(workload_path).resolve()),
            hardware_path=str(Path(hardware_path).resolve()),
            summary_dict=summary_dict,
        )
        return summary_dict

    def _load_exp_context(self, experiment_id: str) -> tuple[dict[str, Any], WorkloadSpec, HardwareProfile]:
        rec = self.cost_store.load_experiment(experiment_id)
        if not rec:
            raise ValueError(f"Experiment '{experiment_id}' not found. Run `macro-sim` first.")
        workload = WorkloadSpec.from_file(rec["workload_path"])
        hw = HardwareProfile.from_file(rec["hardware_path"])
        overrides = rec["summary"].get("overrides", {})
        if overrides.get("graph_mode"):
            workload.graph_mode = overrides["graph_mode"]
        if overrides.get("hccl_mode"):
            hw.hccl_expansion_mode = overrides["hccl_mode"]
        return rec, workload, hw

    def _find_op(self, workload: WorkloadSpec, op_id: str) -> WorkloadOpSpec:
        for op in workload.ops:
            if op.op_id == op_id:
                return op
        raise ValueError(f"Operator '{op_id}' not found in workload '{workload.name}'.")

    def diagnose_experiment(self, experiment_id: str) -> dict[str, Any]:
        rec, workload, hw = self._load_exp_context(experiment_id)
        exp_dir = self.workspace_dir / "experiments" / experiment_id
        summary = self.simulator.simulate(
            workload=workload,
            hw=hw,
            experiment_id=experiment_id,
            trace_output_path=exp_dir / "trace_view.json",
        )
        findings = self.diagnosis_engine.diagnose(workload, hw, summary)
        md_path = render_markdown_report(summary, findings, exp_dir / f"report_{experiment_id}.md")
        html_path = render_html_dashboard(summary, findings, exp_dir / f"dashboard_{experiment_id}.html")
        return {
            "experiment_id": experiment_id,
            "total_e2e_us": summary.total_e2e_us,
            "findings": [f.to_dict() for f in findings],
            "markdown_report": str(md_path),
            "html_dashboard": str(html_path),
        }

    def drill_down(
        self,
        experiment_id: str,
        op_id: str,
        emit_tools: list[str] | None = None,
    ) -> dict[str, Any]:
        """Extract a hotspot operator and generate msKPP, msOpGen, msKL, and quality scripts."""
        _, workload, hw = self._load_exp_context(experiment_id)
        op = self._find_op(workload, op_id)
        tools = {t.strip().lower() for t in (emit_tools or ["mskpp", "msopgen", "mskl", "quality"])}

        out_dir = self.workspace_dir / "drilldown" / experiment_id / op_id
        out_dir.mkdir(parents=True, exist_ok=True)
        generated: dict[str, Any] = {
            "experiment_id": experiment_id,
            "op_id": op.op_id,
            "op_type": op.op_type,
            "soc_version": hw.soc_version,
            "output_dir": str(out_dir),
            "artifacts": {},
        }

        if "mskpp" in tools:
            generated["artifacts"]["mskpp_script"] = str(
                self.mskpp.generate_dsl_script(op, hw, out_dir / "mskpp")
            )
        if "msopgen" in tools:
            generated["artifacts"]["msopgen"] = self.msopgen.generate_project(op, hw, out_dir / "msopgen")
        if "mskl" in tools:
            generated["artifacts"]["mskl_script"] = str(
                self.mskl.generate_launcher_script(op, hw, out_dir / "mskl", run_mode="cpu")
            )
        if "quality" in tools or "mssanitizer" in tools or "msdebug" in tools or "mstx" in tools:
            generated["artifacts"]["quality_pack"] = self.quality.generate_verification_pack(
                op, hw, out_dir / "quality"
            )
        return generated

    def run_op_sim_and_feedback(
        self,
        base_experiment_id: str,
        op_id: str,
        target_experiment_id: str,
        tool: str = "mskpp",
        speedup_hint: float = 1.35,
        double_buffer: bool = True,
        import_dir: str | Path | None = None,
        feedback_resim: bool = True,
    ) -> dict[str, Any]:
        """Run micro op simulation (msKPP / msOpProf Sim), persist to branch, and optionally feedback-resim."""
        rec, workload, hw = self._load_exp_context(base_experiment_id)
        op = self._find_op(workload, op_id)

        # Clone baseline op costs into target experiment branch
        if target_experiment_id != base_experiment_id:
            self.cost_store.clone_experiment_costs(base_experiment_id, target_experiment_id)

        out_dir = self.workspace_dir / "opsim" / target_experiment_id / op_id
        out_dir.mkdir(parents=True, exist_ok=True)

        tool_norm = tool.lower()
        if import_dir:
            if tool_norm == "mskpp":
                cost_entry = self.mskpp.parse_mskpp_output(import_dir, op, hw, experiment_id=target_experiment_id)
                sim_res = {"mode": "imported_mskpp", "cost_entry": cost_entry}
            else:
                cost_entry = self.msopprof.parse_opprof_dir(
                    import_dir, op, hw, experiment_id=target_experiment_id, is_simulator=True
                )
                sim_res = {"mode": "imported_msopprof", "cost_entry": cost_entry}
        elif tool_norm == "mskpp":
            sim_res = self.mskpp.simulate_op(
                op,
                hw,
                out_dir,
                experiment_id=target_experiment_id,
                speedup_hint=speedup_hint,
                double_buffer=double_buffer,
            )
            cost_entry = sim_res["cost_entry"]
        elif tool_norm in ("msopprof", "msopprof_sim", "simulator"):
            sim_res = self.msopprof.run_simulator(
                op,
                hw,
                out_dir,
                experiment_id=target_experiment_id,
                speedup_hint=speedup_hint,
            )
            cost_entry = sim_res["cost_entry"]
        else:
            raise ValueError(f"Unsupported op-sim tool '{tool}'. Choose 'mskpp' or 'msopprof'.")

        # Apply learned hardware calibration factor for synthetic/simulator estimates
        if not import_dir:
            calib_factor = self.cost_store.get_calibration_factor(hw.soc_version, op.op_type)
            cost_entry.calibration_factor = calib_factor

        # Replace prior baseline cost for this specific op inside the new experiment branch
        self.cost_store.replace_op_cost(cost_entry)

        result: dict[str, Any] = {
            "base_experiment_id": base_experiment_id,
            "target_experiment_id": target_experiment_id,
            "tool": tool_norm,
            "mode": sim_res["mode"],
            "updated_op_cost": cost_entry.to_dict(),
        }

        if feedback_resim:
            overrides = rec["summary"].get("overrides", {})
            new_summary = self.run_macro_sim(
                workload_path=rec["workload_path"],
                hardware_path=rec["hardware_path"],
                experiment_id=target_experiment_id,
                fallback_experiment_id=base_experiment_id,
                graph_mode=overrides.get("graph_mode"),
                hccl_mode=overrides.get("hccl_mode"),
            )
            diff_res = self.diff_experiments(base_experiment_id, target_experiment_id)
            result["feedback_summary"] = {
                "total_e2e_us": new_summary["total_e2e_us"],
                "reports": new_summary["reports"],
            }
            result["diff"] = diff_res

        return result

    def diff_experiments(self, base_exp: str, target_exp: str) -> dict[str, Any]:
        b_rec = self.cost_store.load_experiment(base_exp)
        t_rec = self.cost_store.load_experiment(target_exp)
        if not b_rec:
            raise ValueError(f"Base experiment '{base_exp}' not found.")
        if not t_rec:
            raise ValueError(f"Target experiment '{target_exp}' not found.")
        diff_path = self.workspace_dir / "diffs" / f"diff_{base_exp}_vs_{target_exp}.md"
        return render_diff_report(b_rec["summary"], t_rec["summary"], diff_path)

    def calibrate_experiment(
        self,
        experiment_id: str,
        msprof_path: str | Path,
        calibrated_exp_id: str | None = None,
    ) -> dict[str, Any]:
        rec, workload, hw = self._load_exp_context(experiment_id)
        target_exp = calibrated_exp_id or f"{experiment_id}_calibrated"
        baseline_sim = self.simulator.simulate(workload=workload, hw=hw, experiment_id=experiment_id)
        calib_report = self.calibration_engine.calibrate_from_msprof(
            msprof_path=msprof_path,
            sim_summary=baseline_sim,
            hw=hw,
            experiment_id=target_exp,
        )
        # Re-run macro simulation using the newly calibrated real_msprof costs
        self.run_macro_sim(
            workload_path=rec["workload_path"],
            hardware_path=rec["hardware_path"],
            experiment_id=target_exp,
            fallback_experiment_id=experiment_id,
        )
        out_json = self.workspace_dir / "calibrations" / f"calib_{target_exp}.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(calib_report, indent=2, ensure_ascii=False), encoding="utf-8")
        calib_report["report_path"] = str(out_json)
        return calib_report
