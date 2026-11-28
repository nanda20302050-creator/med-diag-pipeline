"""Tests for local patient explainability and PDF clinical report output."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration import build_calibrated_pipeline
from src.explainability import explain_patient
from src.generate_patient_report import generate_patient_pdf_bytes
from src.preprocessing import load_and_split_data
from src.train_logistic import train_model as train_lr
from src.train_random_forest import train_model as train_rf
from src.train_stacking import train_model as train_stack
from src.train_xgboost import train_model as train_xgb


class TestExplainabilityAndPdf(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test, _ = load_and_split_data()
        cls.sample_row = cls.X_test.iloc[[0]].copy()

    def test_explain_patient_additive_identity(self):
        rf = train_rf(self.X_train, self.y_train)
        cal_rf = build_calibrated_pipeline(rf, self.X_train, self.y_train, method="sigmoid", cv=5)
        lr = train_lr(self.X_train, self.y_train)
        xgb = train_xgb(self.X_train, self.y_train)
        stack = train_stack(self.X_train, self.y_train)

        for pipe in (rf, cal_rf, lr, xgb, stack):
            exp = explain_patient(pipe, self.sample_row)
            self.assertEqual(len(exp["contributions"]), 12)
            reconstructed = exp["base_value"] + sum(c["contribution"] for c in exp["contributions"])
            self.assertAlmostEqual(reconstructed, exp["predicted_probability"], places=4)

    def test_pdf_generation_valid_structure(self):
        rf = train_rf(self.X_train, self.y_train)
        exp = explain_patient(rf, self.sample_row)
        assessment = {
            "probability": exp["predicted_probability"],
            "model": "RandomForestClassifier",
            "assessed_at": "08:30:00",
            "inputs": self.sample_row.iloc[0].to_dict(),
        }
        pdf_bytes = generate_patient_pdf_bytes(
            assessment=assessment,
            explanation=exp,
            biomarker_flags={"ejection_fraction": "CRITICAL LOW"},
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        self.assertIn(b"%%EOF", pdf_bytes)
        self.assertIn(b"CLINICAL RISK VERDICT", pdf_bytes)
        self.assertGreater(len(pdf_bytes), 1000)


if __name__ == "__main__":
    unittest.main()
