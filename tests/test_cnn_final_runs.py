"""Checks for the final-runs CNN workflow without fitting a model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from models.cnn_1d import data, train
from models.cnn_1d.evaluate import metrics, report
from models.cnn_1d.predict import predict


class FinalRunsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        root_patch = patch.object(data, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.runs = data.source_root("final_runs")
        self.run = self.write_label("run_0001", "failing")
        (self.run / "features").mkdir()
        self.label_change = self.run / "labels/label_changes.json"
        self.windows = pd.DataFrame({
            "run_id": ["run_0001"] * 3,
            "window_id": ["window_0001", "window_0002", "window_0003"],
            "window_start_utc": [f"2026-12-01T00:00:0{i}Z" for i in (0, 2, 4)],
            "window_end_utc": [f"2026-12-01T00:00:1{i}Z" for i in (0, 2, 4)],
            "printer_health": ["healthy", "failing", "healthy"],
        })
        self.annotation = dict(
            run_id=self.run.name, label="printer_health", print_label="failing",
            first_failing_window="window_0002", last_failing_window="window_0002",
            first_failing_window_start_utc=self.windows.window_start_utc.iloc[1],
            windows=3, healthy_windows=2, failing_windows=1,
        )
        self.label_change.write_text(json.dumps(self.annotation))
        self.write_features()

    def write_label(self, name, label):
        run = self.runs / name
        (run / "labels").mkdir(parents=True)
        (run / "labels/print_labels.csv").write_text(f"run_id,printer_health\n{name},{label}\n")
        return run

    def write_features(self, sensor=None):
        for stream, frame, features in (
            ("api", self.windows, data.FEATURES[:6]),
            ("sensor", self.windows.iloc[::-1] if sensor is None else sensor, data.FEATURES[6:]),
        ):
            frame.assign(**dict.fromkeys(features, 1.0)).to_csv(
                self.run / f"features/{stream}_features.csv", index=False
            )

    def load(self):
        return data.load_final_features(self.run, data.print_label("final_runs", self.run.name))

    def test_mixed_labels_and_out_of_order_csv_rows(self):
        frame = self.load()
        self.assertEqual(frame.printer_health.map(data.HEALTH_LABELS).tolist(), [0, 1, 0])
        self.assertEqual(data.labels("final_runs", [self.run.name]), [1])
        self.assertEqual(frame.columns[-13:].tolist(), data.FEATURES)
        data.window_schedule(frame)

    def test_rejects_disagreeing_feature_files(self):
        for column, value, error in (
            ("window_id", "window_0009", "different windows"),
            ("window_start_utc", "2026-12-01T00:00:01Z", "window_start_utc differs"),
            ("printer_health", "failing", "printer_health differs"),
        ):
            with self.subTest(column=column):
                sensor = self.windows.copy()
                sensor.loc[0, column] = value
                self.write_features(sensor)
                with self.assertRaisesRegex(ValueError, error):
                    self.load()

    def test_rejects_wrong_or_missing_annotation(self):
        self.annotation["last_failing_window"] = "window_0003"
        self.label_change.write_text(json.dumps(self.annotation))
        with self.assertRaisesRegex(ValueError, "annotated switch"):
            self.load()
        self.label_change.unlink()
        with self.assertRaisesRegex(ValueError, "require label_changes"):
            self.load()

    def test_rejects_print_label_disagreement(self):
        with self.assertRaisesRegex(ValueError, "disagree with the print label"):
            data.load_final_features(self.run, "healthy")

    def test_cache_records_label_schema_and_annotation(self):
        (self.run / "raw").mkdir()
        (self.run / "raw/sensor_raw.csv").write_text("run_id,timestamp_utc,receipt_utc,record_json\n")
        (self.run / "settings.json").write_text('{"feature_version": 5}')
        cfg = dict(hz=767, coverage=.99, min_span=9.99, max_gap=.0025)
        cache = data.prepare("final_runs", self.run.name, cfg)
        manifest = json.loads((cache / "manifest.json").read_text())
        self.assertEqual(manifest["target"], "printer_health")
        self.assertEqual(manifest["version"], 3)
        self.assertIn("labels/label_changes.json", {Path(name).as_posix() for name in manifest["source_hashes"]})
        counts = data.eligibility_summary([cache])
        self.assertEqual(counts["runs"][0]["label"], 1)
        self.assertEqual(counts["classes"], {
            "0": {"candidate": 2, "eligible": 0}, "1": {"candidate": 1, "eligible": 0},
        })
        self.annotation["first_failing_window_start_utc"] = "2026-12-01T00:00:03Z"
        self.label_change.write_text(json.dumps(self.annotation))
        with self.assertRaisesRegex(ValueError, "annotated switch"):
            data.prepare("final_runs", self.run.name, cfg)

    def test_run_label_and_window_metrics_are_distinct(self):
        frame = pd.DataFrame(dict(
            run_id=[self.run.name], run_true=[1], true=[0], predicted=[0], failing_score=[.1],
        ))
        row = metrics(frame)["per_run"][0]
        self.assertEqual((row["true"], row["healthy_windows"], row["failing_windows"]), (1, 1, 0))
        self.assertEqual(row["confusion_matrix"], [[1, 0], [0, 0]])
        result = report(frame, self.root / "report", "validation", .5, "final_runs")
        self.assertEqual(set(result["targets"]), {"printer_health"})

    def test_split_rejects_missing_and_duplicate_assignments(self):
        self.write_label("run_0002", "healthy")
        self.write_label("run_0003", "failing")
        path = self.runs / "cnn_split.json"
        for dev, test, error in (
            (["run_0001", "run_0001"], ["run_0002"], "duplicate"),
            (["run_0001"], ["run_0001"], "overlapping"),
            (["run_0001"], ["run_0004"], "missing print labels"),
            (["run_0001"], ["run_0002"], "missing assignments"),
        ):
            with self.subTest(error=error):
                path.write_text(json.dumps(dict(train_validation=dev, test=test)))
                with self.assertRaisesRegex(ValueError, error):
                    train.partitions("final_runs")
        path.write_text(json.dumps(dict(train_validation=["run_0003", "run_0001"], test=["run_0002"])))
        self.assertEqual(train.partitions("final_runs"), (["run_0001", "run_0003"], ["run_0002"]))

    def test_prediction_rejects_legacy_provenance_before_loading_weights(self):
        artifacts = self.root / "artifacts"
        artifacts.mkdir()
        (artifacts / "provenance.json").write_text('{"dataset": "mock"}')
        with self.assertRaisesRegex(ValueError, "dataset or target differs"):
            predict(self.root, "final_runs", [self.run.name])

    def test_empty_caches_are_excluded_and_reported(self):
        empty, usable = self.root / "run_0001", self.root / "run_0002"
        empty.mkdir()
        usable.mkdir()
        (empty / "windows.csv").write_text("run_id,true\n")
        (usable / "windows.csv").write_text("run_id,true\nrun_0002,1\n")
        self.assertEqual(data.eligible_caches([empty, usable]), ([usable], ["run_0001"]))

        artifacts = self.root / "artifacts"
        artifacts.mkdir()
        data.dump(artifacts / "config.json", dict(preprocessing={}, threshold=.5))
        data.dump(artifacts / "preprocessing.json", {})
        data.dump(artifacts / "provenance.json", dict(dataset="final_runs", target="printer_health"))
        data.dump(artifacts / "splits.json", dict(validation=[], test=["run_0001"]))
        with patch("models.cnn_1d.predict.prepare", return_value=empty):
            self.assertTrue(predict(self.root, "final_runs", None, evaluation=True).empty)
        result = json.loads((self.root / "test_evaluation/metrics.json").read_text())
        self.assertEqual(result["targets"]["printer_health"]["evaluation"]["skipped_runs"], ["run_0001"])
        self.assertIsNone(result["run_balanced_loss"])
