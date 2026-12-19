"""
Frontend Test Suite for TraceMind using Streamlit AppTest
Verifies that all 6 dashboard pages load, execute, and render without runtime errors.
"""

import os
import sys
import pytest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

os.environ["HOME"] = "/tmp"
os.environ["STREAMLIT_CONFIG_DIR"] = "/tmp/streamlit"
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

from streamlit.testing.v1 import AppTest


def test_app_overview_page():
    """Verify Overview Dashboard renders without exception."""
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception, f"Overview page raised exception: {at.exception}"
    assert "TraceMind" in at.title[0].value


def test_app_failure_analysis_and_diagnosis_flow():
    """Verify Failure Analysis submission and Diagnosis Results transition."""
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    
    # Navigate to Failure Analysis
    at.radio(key="navigation_radio").set_value("Failure Analysis").run()
    assert not at.exception
    assert "Analyze Software Failure" in at.title[0].value

    # Submit a diagnosis
    at.text_input[0].set_value("ZeroDivisionError: division by zero in calculate_average")
    at.text_area[0].set_value('Traceback (most recent call last):\n  File "calc.py", line 12, in avg\n    return sum(nums) / len(nums)\nZeroDivisionError: division by zero')
    at.text_area[1].set_value("def avg(nums):\n    return sum(nums) / len(nums)")
    at.button[0].click().run()
    
    assert not at.exception
    assert at.success
    assert "latest_diagnosis" in at.session_state
    
    # Navigate to Diagnosis Results page
    at.radio(key="navigation_radio").set_value("Diagnosis Results").run()
    assert not at.exception
    assert "Detailed Diagnostic Findings" in at.title[0].value


def test_app_regression_testing_page():
    """Verify Regression Testing page execution for demo suites."""
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    
    # Navigate to Regression Testing
    at.radio(key="navigation_radio").set_value("Regression Testing").run()
    assert not at.exception
    assert "Controlled Regression Testing Environment" in at.title[0].value
    
    # Run the default scenario (ZeroDivisionError - Fixed code)
    at.button[0].click().run()
    assert not at.exception
    assert at.success  # Fixed code should pass


def test_app_history_and_performance_pages():
    """Verify Diagnosis History and Model Performance pages."""
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    
    # Diagnosis History
    at.radio(key="navigation_radio").set_value("Diagnosis History").run()
    assert not at.exception
    assert "Diagnosis History" in at.title[0].value
    
    # Model Performance
    at.radio(key="navigation_radio").set_value("Model Performance").run()
    assert not at.exception
    assert "Machine Learning Model Performance" in at.title[0].value
