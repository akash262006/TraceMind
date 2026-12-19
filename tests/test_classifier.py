"""
Unit Tests for TraceMind Machine Learning Classifier Pipeline
"""

import os
import pytest
import numpy as np
import pandas as pd

from src.data_preprocessing import (
    clean_code_text, combine_diagnostic_fields, load_dataset, get_train_test_data
)
from src.failure_classifier import FailureClassifier

def test_clean_code_text():
    raw = "def test():\n\n\t  x = 10 / 0  \r\n"
    cleaned = clean_code_text(raw)
    assert "10 / 0" in cleaned
    assert "\r" not in cleaned
    assert clean_code_text("") == ""
    assert clean_code_text(None) == ""

def test_combine_diagnostic_fields():
    combined = combine_diagnostic_fields(
        "ZeroDivisionError: division by zero",
        'File "app.py", line 10, in foo',
        "return 1 / 0"
    )
    assert "ERROR_MESSAGE: ZeroDivisionError" in combined
    assert "STACK_TRACE: File" in combined
    assert "CODE_SNIPPET: return 1 / 0" in combined

def test_load_dataset():
    df = load_dataset()
    assert len(df) == 150
    assert "combined_features" in df.columns
    assert df["failure_category"].nunique() == 10

def test_get_train_test_data_stratification():
    X_train, X_test, y_train, y_test, full_df = get_train_test_data(test_size=0.2, random_state=42)
    assert len(X_train) == 120
    assert len(X_test) == 30
    
    # Verify each of the 10 classes has exactly 12 in train and 3 in test
    train_counts = y_train.value_counts()
    test_counts = y_test.value_counts()
    for cat in full_df["failure_category"].unique():
        assert train_counts[cat] == 12
        assert test_counts[cat] == 3

def test_classifier_inference():
    clf = FailureClassifier()
    result = clf.predict(
        error_message="ZeroDivisionError: division by zero",
        stack_trace='File "calc.py", line 5\n  x / 0\nZeroDivisionError: division by zero',
        code_snippet="def div(): return 1 / 0"
    )
    assert result["predicted_category"] == "ZeroDivisionError"
    assert result["confidence_score"] > 0.0
    assert "ZeroDivisionError" in result["class_probabilities"]
    assert len(result["class_probabilities"]) == 10

def test_classifier_empty_input():
    clf = FailureClassifier()
    result = clf.predict("", "", "")
    assert result["predicted_category"] == "Unknown"
    assert result["confidence_score"] == 0.0
