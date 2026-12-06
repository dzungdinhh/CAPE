import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cape import clinical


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
