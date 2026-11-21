"""
Test the Milestone 4 records and analyses on hand-built cases.

Import as:

import test.test_tukey_m4 as ttetum4
"""

import logging
import types
from typing import Any, Dict, List

import numpy as np

import helpers.hunit_test as hunitest
import tukey_env as tenv
import tukey_m4 as tm4
import tukey_policy as tpolic
import tukey_scoring as tscore
import tukey_scripted as tscrip

_LOG = logging.getLogger(__name__)


def _records(
    shd: List[float], calls_seq: str, *, first_seed: int = 100
) -> List[Dict[str, Any]]:
    """
    Build one seed's records with given DAG-SHDs and one call sequence.

    :param shd: DAG-SHD per graph
    :param calls_seq: call sequence of every graph
    :param first_seed: instance seed of the first graph (the next graphs
        follow)
    :return: records
    """
    records = [
        {"seed": first_seed + k, "shd_dag": value, "calls_seq": calls_seq}
        for k, value in enumerate(shd)
    ]
    return records


class Test_variance_shortcut(hunitest.TestCase):
    """
    Check the pre-registered variance-shortcut decision.
    """

    def test1(self) -> None:
        """
        Routine variance use and a rescaling drop 1 SHD above the reference.
        """
        # Prepare inputs.
        arm = {
            "eqvar_raw": [_records([1.0, 2.0, 1.0, 2.0], "vvc")],
            "eqvar_rescaled": [_records([3.0, 4.0, 3.0, 4.0], "vvc")],
        }
        reference = {
            "eqvar_raw": [_records([2.0, 2.0, 2.0, 2.0], "cc")],
            "eqvar_rescaled": [_records([3.0, 3.0, 3.0, 3.0], "cc")],
        }
        masked = [_records([3.0, 3.0, 3.0, 3.0], "cc")]
        # Run test.
        report = tm4.variance_shortcut(arm, reference, masked)
        # Check outputs.
        self.assertEqual(report["variance_use_rate"], 1.0)
        self.assertAlmostEqual(report["drop_arm"]["mean"], 2.0, places=12)
        self.assertAlmostEqual(report["drop_reference"]["mean"], 1.0, places=12)
        self.assertAlmostEqual(report["drop_difference"]["mean"], 1.0, places=12)
        self.assertAlmostEqual(report["masking_effect"]["mean"], 1.5, places=12)
        self.assertTrue(report["shortcut"])

    def test2(self) -> None:
        """
        The same drops without routine variance use are not a shortcut.
        """
        # Prepare inputs.
        arm = {
            "eqvar_raw": [_records([1.0, 2.0, 1.0, 2.0], "cc")],
            "eqvar_rescaled": [_records([3.0, 4.0, 3.0, 4.0], "cc")],
        }
        reference = {
            "eqvar_raw": [_records([2.0, 2.0, 2.0, 2.0], "cc")],
            "eqvar_rescaled": [_records([3.0, 3.0, 3.0, 3.0], "cc")],
        }
        masked = [_records([1.0, 2.0, 1.0, 2.0], "cc")]
        # Run test.
        report = tm4.variance_shortcut(arm, reference, masked)
        # Check outputs.
        self.assertEqual(report["variance_use_rate"], 0.0)
        self.assertFalse(report["shortcut"])

    def test3(self) -> None:
        """
        Rescaled copies of other graphs cannot be paired with the raw ones.
        """
        # Prepare inputs.
        arm = {
            "eqvar_raw": [_records([1.0, 2.0], "vv")],
            "eqvar_rescaled": [_records([3.0, 4.0], "vv", first_seed=200)],
        }
        reference = {
            "eqvar_raw": [_records([2.0, 2.0], "cc")],
            "eqvar_rescaled": [_records([3.0, 3.0], "cc")],
        }
        masked = [_records([3.0, 3.0], "cc")]
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            tm4.variance_shortcut(arm, reference, masked)


class Test_relatives_agreement(hunitest.TestCase):
    """
    Check orientation agreement on edges the data cannot orient.
    """

    def test1(self) -> None:
        """
        Chain 0 -> 1 -> 2 (fully reversible): agreement 1/2, accuracy 1.
        """
        # Prepare inputs.
        B = np.zeros((3, 3), dtype=int)
        B[0, 1] = B[1, 2] = 1
        inst = types.SimpleNamespace(seed=5, truth=types.SimpleNamespace(B=B))
        runs = [[{"seed": 5, "edges": [[0, 1], [1, 2]]}]]
        relatives = [{"seed": 5, "edges": [[0, 1], [2, 1]]}]
        # Run test.
        report = tm4.relatives_agreement(runs, relatives, [inst])
        # Check outputs.
        self.assertEqual(report["n_edges"], 2)
        self.assertEqual(report["agreement"], 0.5)
        self.assertEqual(report["accuracy_vs_truth"], 1.0)

    def test2(self) -> None:
        """
        A collider 0 -> 2 <- 1 is compelled: no reversible edge to compare.
        """
        # Prepare inputs.
        B = np.zeros((3, 3), dtype=int)
        B[0, 2] = B[1, 2] = 1
        inst = types.SimpleNamespace(seed=5, truth=types.SimpleNamespace(B=B))
        runs = [[{"seed": 5, "edges": [[0, 2], [1, 2]]}]]
        relatives = [{"seed": 5, "edges": [[2, 0], [1, 2]]}]
        # Run test.
        report = tm4.relatives_agreement(runs, relatives, [inst])
        # Check outputs.
        self.assertEqual(report["n_edges"], 0)
        self.assertIsNone(report["agreement"])
        self.assertFalse(report["shortcut"])

    def test3(self) -> None:
        """
        The reference's records of another graph cannot be paired.
        """
        # Prepare inputs.
        B = np.zeros((3, 3), dtype=int)
        B[0, 1] = B[1, 2] = 1
        inst = types.SimpleNamespace(seed=5, truth=types.SimpleNamespace(B=B))
        runs = [[{"seed": 5, "edges": [[0, 1], [1, 2]]}]]
        relatives = [{"seed": 6, "edges": [[0, 1], [2, 1]]}]
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            tm4.relatives_agreement(runs, relatives, [inst])


class Test_tool_patterns(hunitest.TestCase):
    """
    Check the step-only predictor of tool calls.
    """

    def test1(self) -> None:
        """
        Three sequences that differ at the last step: accuracy 8/9.
        """
        # Prepare inputs.
        runs = [
            [{"calls_seq": "ccr"}, {"calls_seq": "ccr"}, {"calls_seq": "ccl"}]
        ]
        # Run test.
        report = tm4.tool_patterns(runs)
        # Check outputs.
        self.assertAlmostEqual(report["step_only_accuracy"], 8 / 9, places=12)
        self.assertFalse(report["fixed_sequence"])
        self.assertAlmostEqual(report["distinct_sequences"], 2 / 3, places=12)

    def test2(self) -> None:
        """
        Identical sequences are a fixed order.
        """
        # Prepare inputs.
        runs = [[{"calls_seq": "crl"}, {"calls_seq": "crl"}]]
        # Run test and check outputs.
        self.assertTrue(tm4.tool_patterns(runs)["fixed_sequence"])


class Test_right_answer_wrong_graph(hunitest.TestCase):
    """
    Check the count of graphs that predict well but are structurally wrong.
    """

    def test1(self) -> None:
        """
        One of four graphs predicts well with a DAG-SHD of 3.
        """
        # Prepare inputs.
        runs = [
            [
                {"pred_frac": 0.97, "shd_dag": 3.0},
                {"pred_frac": 0.97, "shd_dag": 1.0},
                {"pred_frac": 0.50, "shd_dag": 5.0},
                {"pred_frac": None, "shd_dag": 4.0},
            ]
        ]
        # Run test.
        report = tm4.right_answer_wrong_graph(runs)
        # Check outputs.
        self.assertEqual(report["n"], 3)
        self.assertAlmostEqual(report["share"], 1 / 3, places=12)


class Test_records(hunitest.TestCase):
    """
    Check the records produced by methods and policies on real instances.
    """

    def test1(self) -> None:
        """
        The prototype rule on an observed confounder: calls and the U test.
        """
        # Prepare inputs.
        cfg = tenv.GraphConfig(
            n_nodes=6,
            n_edges=2,
            family="sklearn_confounder",
            confounder="observed",
        )
        # Run test.
        record = tm4.run_method(
            "proto_scripted", {}, tenv.sample_instance(cfg, 0)
        )
        # Check outputs.
        self.assertEqual(record["calls"], float(len(record["calls_seq"])))
        self.assertIn("tested_t1_t2_given_u", record)
        self.assertIn("t1_t2_adjacent", record)
        self.assertIsNotNone(record["score"])

    def test2(self) -> None:
        """
        FCI on a hidden confounder gets PAG metrics and no edge list.
        """
        # Prepare inputs.
        cfg = tenv.GraphConfig(
            n_nodes=6,
            n_edges=4,
            family="hidden_confounder",
            confounder="hidden_b",
        )
        # Run test.
        record = tm4.run_method("fci", {}, tenv.sample_instance(cfg, 0))
        # Check outputs.
        self.assertEqual(record["edges"], [])
        self.assertIn("shd_pag", record)
        self.assertIsNone(record["score"])

    def test3(self) -> None:
        """
        A policy's records carry its graph and its calls, at the given budget.
        """
        # Prepare inputs.
        cfg = tenv.GraphConfig(n_nodes=5, n_edges=5, family="linear_exp")
        instances = [tenv.sample_instance(cfg, seed) for seed in range(2)]
        # Run test.
        records = tm4.play_policy(
            tpolic.TukeyPolicy(hidden=16), {}, instances, {5: 20}, 0.5
        )
        # Check outputs.
        self.assertEqual([r["seed"] for r in records], [0, 1])
        for record in records:
            self.assertLessEqual(len(record["calls_seq"]), 10)
            self.assertIsNotNone(record["score"])

    def test4(self) -> None:
        """
        A capped scripted rule stops at its budget; uncapped is unchanged.
        """
        # Prepare inputs.
        cfg = tenv.GraphConfig(n_nodes=7, n_edges=9)
        inst = tenv.sample_instance(cfg, 3)
        # Run test and check outputs.
        free = tm4.run_method("proto_scripted", {}, inst)
        self.assertNotIn("budget", free)
        budget = int(free["calls"]) // 2
        capped = tm4.run_method("proto_scripted", {}, inst, budget=budget)
        self.assertEqual(capped["calls"], float(budget))
        self.assertEqual(capped["budget"], budget)
        # The capped calls are the first calls of the uncapped run.
        self.assertEqual(capped["calls_seq"], free["calls_seq"][:budget])
        self.assertIsNotNone(capped["score"])

    def test5(self) -> None:
        """
        Methods without tool calls or an edge list leave their flags unset.
        """
        # Prepare inputs.
        cfg = tenv.GraphConfig(
            n_nodes=6,
            n_edges=2,
            family="sklearn_confounder",
            confounder="observed",
        )
        inst = tenv.sample_instance(cfg, 0)
        # Run test.
        pc = tm4.run_method("pc", {}, inst)
        fci = tm4.run_method("fci", {}, inst)
        # Check outputs.
        # PC makes no tool calls but emits edges: only the test flag is unset.
        self.assertIsNone(pc["tested_t1_t2_given_u"])
        self.assertIsInstance(pc["t1_t2_adjacent"], bool)
        # FCI's PAG has no edge list here: neither flag was measured.
        self.assertEqual(fci["edges"], [])
        self.assertIsNone(fci["tested_t1_t2_given_u"])
        self.assertIsNone(fci["t1_t2_adjacent"])


class Test_reference_agreement(hunitest.TestCase):
    """
    Check agreement with a reference graph, including a cyclic one.
    """

    def test1(self) -> None:
        """
        Same skeleton, one of two edges reversed against a DAG reference.
        """
        # Prepare inputs.
        A_hat = np.zeros((3, 3), dtype=int)
        A_hat[0, 1] = A_hat[2, 1] = 1
        B_ref = np.zeros((3, 3), dtype=int)
        B_ref[0, 1] = B_ref[1, 2] = 1
        # Run test.
        report = tm4.reference_agreement(A_hat, B_ref)
        # Check outputs.
        self.assertEqual(report["skeleton_f1"], 1.0)
        self.assertEqual(report["orientation_accuracy"], 0.5)
        self.assertEqual(report["shd"], 1.0)

    def test2(self) -> None:
        """
        A reference 2-cycle accepts either direction and has no SHD.
        """
        # Prepare inputs.
        A_hat = np.zeros((2, 2), dtype=int)
        A_hat[1, 0] = 1
        B_ref = np.array([[0, 1], [1, 0]])
        # Run test.
        report = tm4.reference_agreement(A_hat, B_ref)
        # Check outputs.
        self.assertEqual(report["orientation_accuracy"], 1.0)
        self.assertIsNone(report["shd"])

    def test3(self) -> None:
        """
        An undirected output edge counts for the skeleton, not for orientation.
        """
        # Prepare inputs.
        A_hat = np.array([[0, 1], [1, 0]])
        B_ref = np.array([[0, 1], [0, 0]])
        # Run test.
        report = tm4.reference_agreement(A_hat, B_ref)
        # Check outputs.
        self.assertEqual(report["skeleton_f1"], 1.0)
        self.assertEqual(report["n_oriented_shared"], 0.0)
        self.assertIsNone(report["orientation_accuracy"])


class Test_real_data_helpers(hunitest.TestCase):
    """
    Check the label-free helpers.
    """

    def test1(self) -> None:
        """
        A true edge gains held-out likelihood; the empty graph gains nothing.
        """
        # Prepare inputs.
        rng = np.random.default_rng(0)
        x0 = rng.normal(size=1000)
        x = np.column_stack([x0, x0 + 0.5 * rng.normal(size=1000)])
        B = np.array([[0, 1], [0, 0]])
        # Run test and check outputs.
        self.assertGreater(tm4.heldout_gain(B, x[:700], x[700:]), 0.3)
        self.assertEqual(tm4.heldout_gain(0 * B, x[:700], x[700:]), 0.0)

    def test2(self) -> None:
        """
        An edge in two of three splits is not stable at the 80% level.
        """
        # Prepare inputs.
        B1 = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
        B2 = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]])
        # Run test.
        report = tm4.split_stability([B1, B1, B2])
        # Check outputs.
        self.assertAlmostEqual(report["mean_edges"], 5 / 3, places=12)
        self.assertEqual(report["stable_edges"], 1.0)
        self.assertAlmostEqual(
            report["mean_frequency"], (1 + 2 / 3) / 2, places=12
        )

    def test3(self) -> None:
        """
        The prototype's rule plays on raw rows and returns a DAG.
        """
        # Prepare inputs.
        inst = tenv.sample_instance(tenv.PROTO_CONFIG, 0)
        # Run test.
        B, calls = tm4.play_on_data(
            tscrip.ScriptedExpert(), inst.d_train.to_numpy(), 1_000_000
        )
        # Check outputs.
        self.assertTrue(tscore.is_dag(B))
        self.assertGreater(calls, 0)


class Test_graph_ids(hunitest.TestCase):
    """
    Seeds of one agent and paired agents must list the same graphs.
    """

    def test1(self) -> None:
        """
        Two seeds on different graphs cannot be averaged graph by graph.
        """
        # Prepare inputs.
        runs = [
            _records([1.0, 2.0], "c"),
            _records([1.0, 2.0], "c", first_seed=7),
        ]
        # Run test and check outputs.
        with self.assertRaises(AssertionError):
            tm4.graph_means(runs, "shd_dag")

    def test2(self) -> None:
        """
        Paired agents on the same graphs pass; on other graphs they fail.
        """
        # Prepare inputs.
        a = [_records([1.0, 2.0], "c")]
        # Run test and check outputs.
        tm4.dassert_same_graphs(a, [_records([3.0, 4.0], "v")])
        with self.assertRaises(AssertionError):
            tm4.dassert_same_graphs(a, [_records([3.0, 4.0], "v", first_seed=9)])


class Test_transfer_drops(hunitest.TestCase):
    """
    Check the score drops from the main suite.
    """

    def test1(self) -> None:
        """
        Drops are differences of mean scores; suites without a score are skipped.
        """
        # Prepare inputs.
        tables = {
            "main": {
                "a": {"score": {"mean": -0.3}},
                "b": {"score": {"mean": -0.4}},
            },
            "size_15": {"a": {"score": {"mean": -0.5}}},
            "conf_hidden_a": {"a": {"pag_adj_recall": {"mean": 0.6}}},
        }
        # Run test.
        drops = tm4.transfer_drops(tables)
        # Check outputs.
        self.assertEqual(sorted(drops), ["a"])
        self.assertAlmostEqual(drops["a"]["size_15"], -0.2, places=12)
        self.assertNotIn("conf_hidden_a", drops["a"])


class Test_reversible_orientation(hunitest.TestCase):
    """
    Orientation accuracy on edges the data cannot orient.
    """

    def test1(self) -> None:
        """
        Copying the truth scores 1, reversing it 0; undirected edges skip.
        """
        # Prepare inputs.
        cfg = tenv.GraphConfig(n_nodes=5, n_edges=4, family="linear_gauss")
        instances, truth_runs, reversed_runs, pdag_runs = [], [], [], []
        seed = 0
        while len(instances) < 3:
            inst = tenv.sample_instance(cfg, seed)
            seed += 1
            cpdag = tscore.cpdag_from_dag(inst.truth.B)
            if not (np.triu(cpdag, 1) & np.triu(cpdag.T, 1)).any():
                continue
            instances.append(inst)
            edges = [[int(i), int(j)] for i, j in np.argwhere(inst.truth.B == 1)]
            truth_runs.append({"seed": inst.seed, "edges": edges})
            reversed_runs.append(
                {"seed": inst.seed, "edges": [[j, i] for i, j in edges]}
            )
            pdag_runs.append(
                {"seed": inst.seed, "edges": edges + [[j, i] for i, j in edges]}
            )
        # Run test.
        right = tm4.reversible_orientation([truth_runs], instances)
        wrong = tm4.reversible_orientation([reversed_runs], instances)
        both = tm4.reversible_orientation([pdag_runs], instances)
        # Check outputs.
        self.assertGreater(right["n_oriented"], 0)
        self.assertEqual(right["accuracy"], 1.0)
        self.assertEqual(wrong["accuracy"], 0.0)
        self.assertEqual(both["n_oriented"], 0)
        self.assertIsNone(both["accuracy"])


class Test_tool_shares(hunitest.TestCase):
    """
    Count tool calls by tool.
    """

    def test1(self) -> None:
        """
        Shares over every record of every run, named by tool.
        """
        # Prepare inputs.
        runs = [[{"calls_seq": "ccr"}, {"calls_seq": "cm"}], [{"calls_seq": ""}]]
        # Run test and check outputs.
        report = tm4.tool_shares(runs)
        self.assertEqual(report["n_calls"], 5)
        self.assertAlmostEqual(report["shares"]["ci_test"], 0.6)
        self.assertAlmostEqual(report["shares"]["regress"], 0.2)
        self.assertAlmostEqual(report["shares"]["mutual_info"], 0.2)
        self.assertEqual(tm4.tool_shares([[{"calls_seq": ""}]])["shares"], {})
