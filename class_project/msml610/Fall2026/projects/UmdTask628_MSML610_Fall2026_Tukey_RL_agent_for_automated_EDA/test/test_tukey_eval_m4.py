"""
Test the Milestone 4 and real-data evaluation (split from `test_tukey_eval.py`).

Import as:

import test.test_tukey_eval_m4 as ttetuevm
"""

import dataclasses
import hashlib
import json
import logging
import os
import types
import unittest.mock as umock

import torch

import helpers.hunit_test as hunitest
import tukey_eval_m4 as tevm4
import tukey_features as tfeat
import tukey_policy as tpolic
import tukey_sets as tsets

_LOG = logging.getLogger(__name__)


class Test_m4_report_access(hunitest.TestCase):
    """
    Check that the M4 report refuses sealed inputs outside a frozen run.
    """

    def test1(self) -> None:
        """
        Records from `T_m4_*` suites need a freeze name.
        """
        # Prepare inputs.
        root = self.get_scratch_space()
        path = os.path.join(root, "out.json")
        with open(path, "w") as file:
            json.dump(
                {"agent": "m3", "suites": {"T_m4_main": [{"score": -0.3}]}}, file
            )
        # Run test and check outputs.
        with self.assertRaises(AssertionError) as context:
            tevm4._m4_report(
                [path], "configs/sets", os.path.join(root, "r.json")
            )
        self.assertIn("Sealed sets need --freeze_name", str(context.exception))


class Test_tukey_eval_m4_py(hunitest.TestCase):
    """
    End-to-end tests of the `tukey_eval_m4.py` executable.
    """

    def test1(self) -> None:
        """
        Test that `--dry_run` runs no action and writes no output.
        """
        # Prepare inputs.
        out = os.path.join(self.get_scratch_space(), "pc.json")
        argv = ["tukey_eval_m4.py", "m4_methods", "--method", "pc"]
        argv += ["--suites", "V_m4_main", "--out", out, "--dry_run"]
        parser = tevm4._parse()
        # Run test.
        with umock.patch("sys.argv", argv):
            tevm4._main(parser)
        # Check outputs.
        self.assertFalse(os.path.exists(out))

def _save_untrained_policy(path: str, toolset: str) -> None:
    """
    Save an untrained policy in the trainer's checkpoint format.

    :param path: checkpoint file
    :param toolset: tool set
    """
    torch.manual_seed(0)
    policy = tpolic.TukeyPolicy(hidden=8, toolset=toolset)
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "config": {"hidden": 8, "toolset": toolset},
            "feature_schema": tfeat.schema_hash(toolset),
        },
        path,
    )

class Test_m4_instances(hunitest.TestCase):
    """
    M4 suites are sampled one at a time, not all at once.
    """

    def test1(self) -> None:
        """
        Nothing is sampled until a suite is requested, then one whole suite.
        """
        # Run test and check outputs.
        suites = tevm4._m4_instances(
            ["V_m4_conf_hidden_a", "V_m4_conf_observed"], "configs/sets", False
        )
        self.assertIsInstance(suites, types.GeneratorType)
        name, instances = next(suites)
        self.assertEqual(name, "V_m4_conf_hidden_a")
        self.assertEqual(len(instances), 200)

class Test_sim_to_real_gap(hunitest.TestCase):
    """
    Compare an agent's Sachs agreement with its simulated graphs.
    """

    def test1(self) -> None:
        """
        Means skip undefined values; a cyclic reference has no SHD entry.
        """
        # Prepare inputs.
        values = {
            "pc": {
                "skeleton_f1": [0.5, 0.7, 0.9],
                "orientation_accuracy": [None, 1.0, 0.5],
                "shd": [4.0, 6.0, 8.0],
            }
        }
        sachs = {
            "pc": {
                "agreement": {
                    "bnlearn": {
                        "skeleton_f1": 0.6,
                        "orientation_accuracy": 0.25,
                        "shd": 7.0,
                    },
                    "zenodo": {
                        "skeleton_f1": 0.7,
                        "orientation_accuracy": None,
                        "shd": None,
                    },
                }
            }
        }
        # Run test.
        gap = tevm4._sim_to_real_gap(values, sachs)
        # Check outputs.
        bnlearn = gap["pc"]["bnlearn"]
        self.assertAlmostEqual(bnlearn["skeleton_f1"]["sim_mean"], 0.7)
        self.assertAlmostEqual(bnlearn["skeleton_f1"]["difference"], -0.1)
        self.assertAlmostEqual(
            bnlearn["skeleton_f1"]["share_sim_at_or_below"], 1 / 3
        )
        self.assertAlmostEqual(bnlearn["orientation_accuracy"]["sim_mean"], 0.75)
        self.assertAlmostEqual(
            bnlearn["orientation_accuracy"]["share_sim_at_or_below"], 0.0
        )
        self.assertAlmostEqual(bnlearn["shd"]["difference"], 1.0)
        self.assertAlmostEqual(
            gap["pc"]["zenodo"]["skeleton_f1"]["share_sim_at_or_below"], 2 / 3
        )
        self.assertEqual(sorted(gap["pc"]["zenodo"]), ["skeleton_f1"])
