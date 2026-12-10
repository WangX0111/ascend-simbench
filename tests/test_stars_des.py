"""Unit tests for STARS/SQ-CQ dispatch DES simulator (Hostbound, SQ backpressure, HCCL overlap)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from ascendforge.core.schema import HardwareProfile, WorkloadSpec
from ascendforge.core.trace_io import parse_chrome_trace_ops
from ascendforge.simulator.stars_des import StarsDispatchSimulator


ROOT = Path(__file__).resolve().parents[1]


class TestStarsDispatchSimulator(unittest.TestCase):
    def setUp(self) -> None:
        self.hw_a3 = HardwareProfile.from_file(ROOT / "configs/hardware/ascend_a3_910c.yaml")
        self.hw_a5 = HardwareProfile.from_file(ROOT / "configs/hardware/ascend_a5_950.yaml")
        self.decode_wl = WorkloadSpec.from_file(ROOT / "configs/workloads/demo_llm_decode.yaml")
        self.train_wl = WorkloadSpec.from_file(ROOT / "configs/workloads/demo_llm_train.yaml")

    def test_graph_mode_reduces_hostbound_gap(self) -> None:
        sim = StarsDispatchSimulator()
        eager_res = sim.simulate(self.decode_wl, self.hw_a3, experiment_id="eager")

        graph_wl = WorkloadSpec.from_file(ROOT / "configs/workloads/demo_llm_decode.yaml")
        graph_wl.graph_mode = "graph"
        graph_res = sim.simulate(graph_wl, self.hw_a3, experiment_id="graph")

        self.assertGreater(eager_res.total_host_bound_gap_us, graph_res.total_host_bound_gap_us)
        self.assertLess(graph_res.total_e2e_us, eager_res.total_e2e_us)

    def test_hccl_aiv_expansion_reduces_sq_occupancy(self) -> None:
        sim = StarsDispatchSimulator()
        host_exp_res = sim.simulate(self.decode_wl, self.hw_a3, experiment_id="hccl_host")

        hw_aiv = HardwareProfile.from_file(ROOT / "configs/hardware/ascend_a3_910c.yaml")
        hw_aiv.hccl_expansion_mode = "AIV"
        aiv_exp_res = sim.simulate(self.decode_wl, hw_aiv, experiment_id="hccl_aiv")

        self.assertGreater(host_exp_res.max_sq_occupancy, aiv_exp_res.max_sq_occupancy)

    def test_sq_backpressure_triggers_when_sq_depth_small(self) -> None:
        sim = StarsDispatchSimulator()
        tiny_sq_hw = HardwareProfile.from_file(ROOT / "configs/hardware/ascend_a3_910c.yaml")
        tiny_sq_hw.sq_depth = 4
        res = sim.simulate(self.decode_wl, tiny_sq_hw, experiment_id="tiny_sq")
        self.assertGreater(res.sq_backpressure_events, 0)

    def test_training_comm_overlap_and_pp_bubble(self) -> None:
        sim = StarsDispatchSimulator()
        res = sim.simulate(self.train_wl, self.hw_a3, experiment_id="train_a3")
        # bwd_dp_allreduce_overlap runs on Stream 1 in parallel with bwd_moe_grouped_matmul on Stream 0
        self.assertGreater(res.comm_overlap_ratio, 0.0)
        self.assertLess(res.total_comm_exposed_us, res.total_comm_us)
        self.assertGreater(res.pp_bubble_ratio, 0.2)

    def test_a5_faster_than_a3_and_chrome_trace_roundtrip(self) -> None:
        sim = StarsDispatchSimulator()
        with tempfile.TemporaryDirectory() as tmp:
            trace_a3 = Path(tmp) / "a3_trace.json"
            res_a3 = sim.simulate(self.train_wl, self.hw_a3, trace_output_path=trace_a3)
            res_a5 = sim.simulate(self.train_wl, self.hw_a5)

            self.assertLess(res_a5.total_e2e_us, res_a3.total_e2e_us)
            self.assertTrue(trace_a3.exists())
            parsed = parse_chrome_trace_ops(trace_a3)
            self.assertEqual(len(parsed), len(res_a3.tasks))


if __name__ == "__main__":
    unittest.main()
