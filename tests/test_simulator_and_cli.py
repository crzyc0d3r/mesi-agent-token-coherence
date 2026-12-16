"""Unit tests for Theorem 1 bounds, discrete-event simulation benchmarks, and CLI determinism."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from mesi_token_coherence.cli import main as cli_main
from mesi_token_coherence.simulator import (
    CANONICAL_SEEDS,
    SimulationConfig,
    SimulationEngine,
    analytical_volatility_cliff,
    broadcast_cost,
    coherent_upper_bound,
    savings_lower_bound,
    uniform_savings_lower_bound,
)


class TestTheorem1BoundsAndSimulator(unittest.TestCase):
    def test_theorem1_analytical_bounds_and_validation(self) -> None:
        sizes = [4096, 4096, 4096]
        self.assertEqual(broadcast_cost(4, 40, sizes), 1_966_080)
        self.assertEqual(coherent_upper_bound(4, [4, 4, 4], sizes), 393_216)
        self.assertAlmostEqual(savings_lower_bound(4, 40, [4, 4, 4], sizes), 0.80)
        self.assertAlmostEqual(uniform_savings_lower_bound(4, 40, 0.10), 0.80)
        self.assertAlmostEqual(analytical_volatility_cliff(4, 40), 0.90)

        # Zero edge cases avoid division by zero
        self.assertEqual(broadcast_cost(0, 40, sizes), 0)
        self.assertEqual(savings_lower_bound(0, 40, [2, 2, 2], sizes), 0.0)
        self.assertEqual(uniform_savings_lower_bound(0, 40, 0.10), 0.0)
        self.assertEqual(analytical_volatility_cliff(4, 0), 0.0)

        with self.assertRaises(ValueError):
            broadcast_cost(-1, 40, sizes)
        with self.assertRaises(ValueError):
            coherent_upper_bound(4, [1, 2], [4096])
        with self.assertRaises(ValueError):
            uniform_savings_lower_bound(4, 40, 1.2)
        with self.assertRaises(ValueError):
            uniform_savings_lower_bound(4, 40, float("nan"))

    def test_canonical_scenarios_a_through_d_exceed_theorem1_bounds(self) -> None:
        engine = SimulationEngine()
        summaries = engine.run_canonical_scenarios(CANONICAL_SEEDS)
        self.assertEqual(len(summaries), 4)

        expected = {
            "A": (0.05, 0.85),
            "B": (0.10, 0.80),
            "C": (0.25, 0.65),
            "D": (0.50, 0.40),
        }
        for summary in summaries:
            vol, bound = expected[summary.scenario_id]
            self.assertAlmostEqual(summary.volatility, vol)
            self.assertAlmostEqual(summary.expected_lower_bound, bound)
            self.assertTrue(summary.all_seeds_pass)
            self.assertEqual(len(summary.seed_results), 4)
            for run in summary.seed_results:
                self.assertEqual(run.invariant_violations, 0)
                self.assertGreaterEqual(run.token_savings_ratio, bound)
                self.assertTrue(run.meets_theorem1_bound)

    def test_volatility_cliff_preserves_positive_lazy_savings(self) -> None:
        engine = SimulationEngine()
        cliff = engine.run_volatility_cliff_sweep(seed=20260305)
        self.assertAlmostEqual(cliff["analytical_cliff"], 0.90)
        self.assertEqual(len(cliff["points"]), 8)

        by_v = {pt["volatility"]: pt for pt in cliff["points"]}
        self.assertAlmostEqual(by_v[0.90]["theorem1_lower_bound"], 0.0)
        self.assertLess(by_v[1.00]["theorem1_lower_bound"], 0.0)
        for pt in cliff["points"]:
            self.assertTrue(pt["lazy_positive_savings"])
            self.assertGreater(pt["lazy_savings_ratio"], 0.0)
            self.assertLessEqual(pt["lazy_sync_tokens"], pt["eager_sync_tokens"])

    def test_strategy_comparison_and_pointer_semantics_workload(self) -> None:
        engine = SimulationEngine()
        comp = engine.run_strategy_comparison(volatility=0.10, seed=20260305)
        strats = comp["strategies"]

        b_tok = strats["broadcast"]["sync_tokens"]
        eager_tok = strats["eager"]["sync_tokens"]
        lazy_tok = strats["lazy"]["sync_tokens"]
        lease_tok = strats["lease_10_steps"]["sync_tokens"]
        acc_tok = strats["access_count_k8"]["sync_tokens"]

        self.assertEqual(b_tok, 1_966_080)
        self.assertAlmostEqual(strats["broadcast"]["token_savings_ratio"], 0.0)
        self.assertLess(lazy_tok, eager_tok)
        self.assertLess(lazy_tok, lease_tok)
        self.assertLess(lazy_tok, acc_tok)
        self.assertLess(eager_tok, b_tok)
        self.assertLess(lease_tok, b_tok)
        self.assertLess(acc_tok, b_tok)

        pw = comp["pointer_workload"]
        self.assertGreater(pw["lazy_pointer_fetches"], pw["eager_prepopulated_fetches"])
        self.assertGreater(pw["lazy_pointer_tokens"], pw["eager_prepopulated_tokens"])
        self.assertGreater(pw["eager_prepopulated_hit_rate"], pw["lazy_pointer_hit_rate"])

    def test_scaling_sweeps_and_edge_agent_counts(self) -> None:
        engine = SimulationEngine()
        sweeps = engine.run_scaling_sweeps(seed=20260305)
        self.assertEqual([r["num_agents"] for r in sweeps["by_agents"]], [2, 4, 8, 16])
        self.assertEqual(len(sweeps["by_artifact_sizes"]), 4)
        self.assertEqual(
            [r["num_steps"] for r in sweeps["by_steps"]],
            [5, 10, 20, 40, 50, 100],
        )

        # n=0 and n=1 edge cases
        zero_res = engine.run(SimulationConfig(num_agents=0, num_steps=10))
        self.assertEqual(zero_res.sync_tokens, 0)
        self.assertEqual(zero_res.invariant_violations, 0)

        one_res = engine.run(SimulationConfig(num_agents=1, num_artifacts=2, num_steps=20))
        self.assertEqual(one_res.fetch_count, 2)
        self.assertEqual(one_res.invalidation_tokens, 0)
        self.assertEqual(one_res.invariant_violations, 0)


class TestCLISubcommandsAndDeterminism(unittest.TestCase):
    def _run_cli_json(self, argv: list[str]) -> dict:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(argv)
        self.assertEqual(code, 0)
        return json.loads(buf.getvalue())

    def test_all_cli_subcommands_emit_valid_json(self) -> None:
        ver = self._run_cli_json(["verify", "--json"])
        self.assertTrue(ver["lazy"]["passed"])
        self.assertTrue(ver["eager"]["passed"])
        self.assertFalse(ver["broken_upgrade"]["passed"])
        self.assertEqual(ver["broken_upgrade"]["counterexample_length"], 3)

        scen = self._run_cli_json(["scenarios", "--json"])
        self.assertEqual(len(scen["scenarios"]), 4)

        cliff = self._run_cli_json(["cliff", "--seed", "20260305", "--json"])
        self.assertAlmostEqual(cliff["analytical_cliff"], 0.90)

        strat = self._run_cli_json(["strategies", "--volatility", "0.10", "--json"])
        self.assertIn("pointer_workload", strat)

        scal = self._run_cli_json(["scaling", "--json"])
        self.assertEqual(len(scal["by_agents"]), 4)

        combined = self._run_cli_json(["all", "--json"])
        self.assertIn("verification", combined)
        self.assertIn("scenarios", combined)
        self.assertIn("strategy_comparison", combined)

    def test_cli_rejects_invalid_arguments(self) -> None:
        for bad_args in (
            ["strategies", "--volatility", "1.5"],
            ["strategies", "--volatility", "nan"],
            ["verify", "--agents", "0"],
        ):
            with patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(bad_args)
                self.assertNotEqual(ctx.exception.code, 0)

    def test_subprocess_determinism_across_pythonhashseed(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        outputs: list[str] = []
        for hash_seed in ("17", "99991"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = hash_seed
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONUTF8"] = "1"
            proc = subprocess.run(
                [sys.executable, "main.py", "scenarios", "--json"],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(proc.stdout)
        self.assertEqual(outputs[0], outputs[1])

    def test_readme_mermaid_blocks_have_valid_syntax(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        readme_lines = (repo_root / "README.md").read_text(encoding="utf-8").splitlines()
        in_mermaid = False
        in_state_diagram = False
        mermaid_blocks = 0
        for line in readme_lines:
            stripped = line.strip()
            if stripped == "```mermaid":
                in_mermaid = True
                mermaid_blocks += 1
                continue
            if in_mermaid and stripped == "```":
                in_mermaid = False
                in_state_diagram = False
                continue
            if in_mermaid and stripped.startswith("stateDiagram-v2"):
                in_state_diagram = True
                continue
            if in_state_diagram and "-->" in stripped and ":" in stripped:
                label = stripped.split(":", 1)[1].strip()
                self.assertNotIn(";", label)
        self.assertFalse(in_mermaid)
        self.assertGreaterEqual(mermaid_blocks, 2)


if __name__ == "__main__":
    unittest.main()
