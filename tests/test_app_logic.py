"""Tests for app.py validation, schema drift handling, risk tiering, and flagging."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as clinical_app
from src.preprocessing import load_and_split_data
from src.train_random_forest import train_model as train_rf


class TestAppLogic(unittest.TestCase):
    def test_valid_preset_passes_validation_and_inference(self):
        issues = clinical_app.validate_inputs(clinical_app.LOW_RISK_SAMPLE)
        self.assertEqual(issues, [])

        frame = clinical_app.build_input_frame(clinical_app.LOW_RISK_SAMPLE)
        self.assertEqual(list(frame.columns), clinical_app.FIELD_ORDER)

        X_train, _, y_train, _, _ = load_and_split_data()
        pipe = train_rf(X_train, y_train)
        prob, schema_issue = clinical_app.run_inference(pipe, frame)
        self.assertIsNone(schema_issue)
        self.assertIsNotNone(prob)
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_out_of_bounds_and_null_blocked(self):
        bad = dict(clinical_app.LOW_RISK_SAMPLE)
        bad["age"] = 10.0  # below 18.0
        bad["ejection_fraction"] = None
        issues = clinical_app.validate_inputs(bad)
        self.assertEqual(len(issues), 2)

    def test_schema_drift_detected(self):
        X_train, _, y_train, _, _ = load_and_split_data()
        pipe = train_rf(X_train, y_train)
        frame = clinical_app.build_input_frame(clinical_app.LOW_RISK_SAMPLE)
        drifted = frame[list(reversed(frame.columns))]
        prob, schema_issue = clinical_app.run_inference(pipe, drifted)
        self.assertIsNone(prob)
        self.assertIsNotNone(schema_issue)
        self.assertEqual(schema_issue["expected"], clinical_app.FIELD_ORDER)

    def test_risk_tiers_and_biomarker_flags(self):
        self.assertEqual(clinical_app.risk_tier(0.10)[0], "LOW RISK")
        self.assertEqual(clinical_app.risk_tier(0.50)[0], "MODERATE RISK")
        self.assertEqual(clinical_app.risk_tier(0.85)[0], "HIGH RISK")

        label, cls = clinical_app.classify_biomarker_status("ejection_fraction", 20)
        self.assertEqual(label, "CRITICAL LOW")
        self.assertEqual(cls, "risk")

        label_ok, cls_ok = clinical_app.classify_biomarker_status("serum_sodium", 140)
        self.assertEqual(label_ok, "NORMAL RANGE")
        self.assertEqual(cls_ok, "safe")


if __name__ == "__main__":
    unittest.main()
