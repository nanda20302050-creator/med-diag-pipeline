"""Tests for src.preprocessing and src.validation."""

import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    build_preprocessor,
    load_and_split_data,
    load_dataframe,
    split_feature_groups,
)
from src.validation import validate_clinical_dataframe


class TestPreprocessingAndValidation(unittest.TestCase):
    def test_load_and_split_data_with_time(self):
        X_train, X_test, y_train, y_test, feature_names = load_and_split_data(drop_time=False)
        self.assertEqual(feature_names, FEATURE_COLUMNS)
        self.assertEqual(len(feature_names), 12)
        self.assertEqual(X_train.shape[0] + X_test.shape[0], 299)
        self.assertEqual(X_test.shape[0], 60)
        self.assertEqual(list(X_train.columns), FEATURE_COLUMNS)
        self.assertAlmostEqual(y_train.mean(), y_test.mean(), places=1)
        self.assertEqual(RANDOM_STATE, 42)

    def test_load_and_split_data_drop_time(self):
        X_train, X_test, _, _, feature_names = load_and_split_data(drop_time=True)
        self.assertNotIn("time", feature_names)
        self.assertEqual(len(feature_names), 11)
        self.assertNotIn("time", X_train.columns)
        self.assertNotIn("time", X_test.columns)

    def test_build_preprocessor_unfitted(self):
        numeric, binary = split_feature_groups(FEATURE_COLUMNS)
        pp = build_preprocessor(numeric, binary)
        self.assertFalse(hasattr(pp, "transformers_"))

    def test_validation_rejects_missing_column_and_nulls(self):
        df = load_dataframe()
        bad_missing = df.drop(columns=["serum_creatinine"])
        with self.assertRaises(ValueError):
            validate_clinical_dataframe(bad_missing)

        bad_null = df.copy()
        bad_null.loc[0, "age"] = None
        with self.assertRaises(ValueError):
            validate_clinical_dataframe(bad_null)

        bad_binary = df.copy()
        bad_binary.loc[0, "smoking"] = 5
        with self.assertRaises(ValueError):
            validate_clinical_dataframe(bad_binary)


if __name__ == "__main__":
    unittest.main()
