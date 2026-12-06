import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cape import clinical
from cape.prepare import prepare_iliadd, torch_cpu_permutation


class ClinicalCurve(unittest.TestCase):
    def test_iliadd_run_membership_and_aggregation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Dummy masks for the three requested seed/alpha pairs.
            (root / "initial_masks.json").write_text(
                json.dumps(dict.fromkeys(["1/0.007", "1/0.01", "2/0.01"], "0" * 34))
            )
            fits, policies = [], []

            def run(module, *args):
                if module == "cape.train":
                    fits.append(args[0])
                    return
                options = dict(zip(args[1::2], args[2::2]))
                alpha = options["--alpha"]
                seed = options["--embedding-seed"]
                self.assertEqual(options["--seed"], seed)
                self.assertEqual(
                    options["--initial-masks"], root / "initial_masks.json"
                )
                policies.append((alpha, seed))
                destination = (
                    root / "iliadd" / f"embedding_{seed}" / f"seed_{seed}" / alpha
                )
                destination.mkdir(parents=True)
                (destination / "metrics.json").write_text(
                    json.dumps({"auroc": seed / 4, "avg_cost": seed})
                )

            argv = [
                "cape.clinical",
                "iliadd",
                "--alphas",
                "0.007",
                "0.01",
                "--data",
                directory,
                "--output",
                directory,
            ]
            with (
                patch("sys.argv", argv),
                patch.object(clinical, "run_module", side_effect=run),
            ):
                clinical.main()
            self.assertEqual(fits, ["predictor", "embedding", "embedding", "embedding"])
            self.assertCountEqual(policies, [("0.007", 1), ("0.01", 1), ("0.01", 2)])
            with (root / "curve.csv").open() as handle:
                rows = {row["alpha"]: row for row in csv.DictReader(handle)}
            self.assertEqual(rows["0.007"]["cost_se"], "")
            self.assertEqual(float(rows["0.01"]["auroc"]), 0.375)
            self.assertAlmostEqual(float(rows["0.01"]["auroc_se"]), 0.125)
            self.assertEqual(float(rows["0.01"]["mean_cost"]), 1.5)


class PreparedInputs(unittest.TestCase):
    def test_sequential_cpu_permutations(self):
        rng = np.random.RandomState(0)
        # Two consecutive torch.randperm calls on toy arrays with a seeded CPU generator.
        np.testing.assert_array_equal(
            torch_cpu_permutation(7, rng), [4, 0, 5, 3, 2, 6, 1]
        )
        np.testing.assert_array_equal(torch_cpu_permutation(5, rng), [2, 4, 3, 1, 0])

    def test_iliadd_keeps_observed_zeros_and_missing_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            static = np.arange(26, dtype=float).reshape(1, 1, 26)
            dynamic = np.arange(80, dtype=float).reshape(1, 10, 8)
            dynamic[0, 1, 2] = np.nan
            labels = np.zeros((1, 10))
            for split in ("train", "val", "test"):
                np.savez(
                    root / f"{split}_data.npz", x=dynamic, x_static=static, y=labels
                )
            for _, inputs in prepare_iliadd(root):
                np.testing.assert_array_equal(
                    inputs["x"][:, :, :26], np.repeat(static, 10, axis=1)
                )
                np.testing.assert_array_equal(inputs["x"][:, :, 26:], dynamic)
                np.testing.assert_array_equal(inputs["y"], labels)
