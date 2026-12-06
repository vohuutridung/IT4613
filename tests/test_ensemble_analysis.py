import csv
import gzip
import hashlib
import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from mind_news_metadata.submission_format import format_impression_line
from scripts.ensemble_analysis import (
    COMBINATIONS, KEYS, PREDICTIONS, build_submissions, combination_id,
)


class EnsembleAnalysisTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "result"

    def write_predictions(self, *, mismatch=False):
        groups = (("001", 4), ("002", 2), ("010", 1))
        probabilities = ((.4, .3, .3, .7, .5, .5, .4),
                         (.1, .2, .2, .4, .1, .8, .1),
                         (.3, .4, .4, .9, .4, .7, .5),
                         (.2, .1, .1, .3, .4, .3, .2),
                         (.5, .5, .5, .1, .4, .7, .8))
        for part, name in enumerate(PREDICTIONS):
            path = self.root / name
            rows = 0
            with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([*KEYS, "probability"])
                for impression, size in groups:
                    for position in range(size):
                        news = "different" if mismatch and part == 4 and rows == 4 else f"N{rows}"
                        writer.writerow(["test", impression, position, news, probabilities[part][rows]])
                        rows += 1
            manifest = {
                "status": "LOCAL_PREDICTIONS_WRITTEN", "full_split": True, "split": "test",
                "mask_profile": "test", "rows": rows, "input_artifact_fingerprint": {"data": "fixture"},
                "model_contract_sha256": "fixture-model", "implementation_fingerprint": {"code": "fixture"},
                "checkpoint": {"sha256": str(part)}, "checkpoint_prefix": f"/partition-{part}/checkpoints/model",
                "output_bytes": path.stat().st_size,
                "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            path.with_name(name + ".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return groups, probabilities

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "pandas is required to read scores")
    def test_all_zip_rankings_match_existing_formatter_across_chunks(self):
        import numpy as np

        groups, probabilities = self.write_predictions()
        build_submissions(self.root, self.output, chunk_rows=3)
        self.assertEqual({path.name for path in self.output.iterdir()},
                         {combination_id(combo) + ".zip" for combo in COMBINATIONS})
        for combo in COMBINATIONS:
            expected = []
            offset = 0
            for impression, size in groups:
                scores = [(position, np.mean([probabilities[part][offset + position] for part in combo]))
                          for position in range(size)]
                expected.append(format_impression_line(impression, scores))
                offset += size
            with zipfile.ZipFile(self.output / (combination_id(combo) + ".zip")) as archive:
                self.assertEqual(archive.namelist(), ["prediction.txt"])
                self.assertEqual(archive.read("prediction.txt").decode(), "".join(expected))

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "pandas is required to read scores")
    def test_misaligned_predictions_do_not_publish_submissions(self):
        self.write_predictions(mismatch=True)
        with self.assertRaisesRegex(ValueError, "candidate order or keys"):
            build_submissions(self.root, self.output, chunk_rows=3)
        self.assertFalse(list(self.output.iterdir()))


if __name__ == "__main__":
    unittest.main()
