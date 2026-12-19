"""
Unit Tests for TraceMind Evidence Extraction, Root-Cause Discovery,
Recommendation Engine, Database, and Regression Testing.
"""

import os
import pytest
from src.evidence_extractor import EvidenceExtractor
from src.root_cause import RootCauseDiscoveryEngine
from src.recommendation import RecommendationEngine
from src.database import save_diagnosis, get_all_diagnoses, get_statistics, init_db
from src.regression_testing import RegressionTestRunner, DEMO_TEST_SUITES

def test_evidence_extractor_traceback():
    extractor = EvidenceExtractor()
    err = "KeyError: 'auth_token'"
    trace = 'Traceback (most recent call last):\n  File "server.py", line 45, in authenticate\n    tok = session["auth_token"]\nKeyError: \'auth_token\''
    code = "def authenticate(session):\n    return session['auth_token']"
    
    ev = extractor.extract_evidence(err, trace, code)
    assert ev["exception_type"] == "KeyError"
    assert ev["error_detail"] == "'auth_token'"
    assert ev["file_name"] == "server.py"
    assert ev["line_number"] == 45
    assert ev["function_name"] == "authenticate"
    assert "auth_token" in ev["extracted_tokens"]
    assert any("subscript" in str(s).lower() for s in ev["ast_insights"])

def test_evidence_extractor_syntax_error():
    extractor = EvidenceExtractor()
    invalid_code = "def broken(\n  return 42"
    ev = extractor.extract_evidence("SyntaxError: invalid syntax", "", invalid_code)
    assert any("syntax validation failed" in str(s).lower() for s in ev["ast_insights"])

def test_root_cause_similarity_retrieval():
    engine = RootCauseDiscoveryEngine()
    matches = engine.find_similar_failures(
        error_message="ZeroDivisionError: division by zero",
        stack_trace='File "math.py", line 10, in average\n  avg = sum(lst) / len(lst)',
        code_snippet="def average(lst): return sum(lst) / len(lst)",
        top_k=3
    )
    assert len(matches) == 3
    assert matches[0]["similarity_score"] > 0.0
    assert matches[0]["failure_category"] == "ZeroDivisionError"
    assert "root_cause" in matches[0]

    ranked = engine.rank_root_causes(matches)
    assert len(ranked) == 3
    assert ranked[0]["rank"] == 1
    assert ranked[0]["similarity_score"] >= ranked[1]["similarity_score"]

def test_recommendation_engine():
    recommender = RecommendationEngine()
    ev = {
        "exception_type": "IndexError",
        "file_name": "list_ops.py",
        "line_number": 12,
        "extracted_tokens": ["items"],
        "ast_insights": []
    }
    matches = [{
        "similarity_score": 0.55,
        "error_message": "IndexError: list index out of range",
        "root_cause": "The list was empty.",
        "recommendation": "Check if items: before indexing."
    }]
    rec = recommender.generate_recommendation("IndexError", 0.85, ev, matches)
    assert rec["predicted_category"] == "IndexError"
    assert "root_cause" in rec["most_likely_root_cause"].lower() or "empty" in rec["most_likely_root_cause"].lower()
    assert len(rec["debugging_steps"]) > 0

def test_regression_testing_runner():
    runner = RegressionTestRunner(timeout_seconds=20)
    demo = DEMO_TEST_SUITES["ZeroDivisionError"]
    
    # Buggy code should fail regression tests
    res_buggy = runner.run_tests(demo["original_buggy_code"], demo["test_code"])
    assert res_buggy["passed"] is False
    assert res_buggy["failed_tests"] >= 1
    
    # Fixed code should pass regression tests
    res_fixed = runner.run_tests(demo["proposed_fixed_code"], demo["test_code"])
    assert res_fixed["passed"] is True
    assert res_fixed["passed_tests"] >= 1

def test_sqlite_database_crud(tmp_path):
    test_db = str(tmp_path / "test_tracemind.db")
    init_db(test_db)
    
    rec_id = save_diagnosis(
        error_message="TypeError: unsupported operand type(s)",
        failure_category="TypeError",
        predicted_category="TypeError",
        root_cause="Added string to integer.",
        recommendation="Convert int to str.",
        similarity_score=0.75,
        db_path=test_db
    )
    assert rec_id >= 1
    
    all_recs = get_all_diagnoses(db_path=test_db)
    assert len(all_recs) == 1
    assert all_recs[0]["predicted_category"] == "TypeError"
    
    stats = get_statistics(db_path=test_db)
    assert stats["total_diagnoses"] == 1
    assert stats["category_counts"]["TypeError"] == 1
