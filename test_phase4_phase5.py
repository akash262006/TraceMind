"""
Test Suite for TraceMind Root-Cause Discovery and Evidence Extraction Engines
Demonstrates Root-Cause discovery, AST static analysis, and explanation generation
across multiple realistic Python defect types, plus unknown and sparse edge cases.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.failure_classifier import FailureClassifier
from src.root_cause import RootCauseDiscoveryEngine
from src.evidence_extractor import EvidenceExtractor
from src.recommendation import RecommendationEngine

TEST_SCENARIOS = [
    {
        "category_name": "ZeroDivisionError",
        "description": "Zero denominator in average computation",
        "error_message": "ZeroDivisionError: division by zero in calculate_average",
        "stack_trace": 'Traceback (most recent call last):\n  File "analytics/aggregation.py", line 42, in calculate_average\n    avg = total_sum / count\nZeroDivisionError: division by zero',
        "code_snippet": "def calculate_average(items):\n    total_sum = sum(items)\n    count = len(items)\n    avg = total_sum / count\n    return avg"
    },
    {
        "category_name": "KeyError",
        "description": "Missing dictionary key 'session_id' in session handler",
        "error_message": "KeyError: 'session_id' in session token payload",
        "stack_trace": 'Traceback (most recent call last):\n  File "auth/session.py", line 38, in validate_session\n    sess = context["session_id"]\nKeyError: \'session_id\'',
        "code_snippet": "def validate_session(context):\n    sess = context['session_id']\n    return sess"
    },
    {
        "category_name": "IndexError",
        "description": "Accessing empty command-line arguments list",
        "error_message": "IndexError: list index out of range in sys.argv argument handler",
        "stack_trace": 'Traceback (most recent call last):\n  File "cli/runner.py", line 14, in parse_args\n    filename = sys.argv[1]\nIndexError: list index out of range',
        "code_snippet": "def parse_args():\n    filename = sys.argv[1]\n    return filename"
    },
    {
        "category_name": "AttributeError",
        "description": "Calling .split() on None object in text sanitizer",
        "error_message": "AttributeError: 'NoneType' object has no attribute 'split' in tag parser",
        "stack_trace": 'Traceback (most recent call last):\n  File "text/sanitizer.py", line 19, in split_tags\n    tags = raw_input.split(",")\nAttributeError: \'NoneType\' object has no attribute \'split\'',
        "code_snippet": "def split_tags(raw_input):\n    tags = raw_input.split(',')\n    return tags"
    },
    {
        "category_name": "TypeError",
        "description": "Adding integer counter to string prefix",
        "error_message": "TypeError: can only concatenate str (not \"int\") to str in logger",
        "stack_trace": 'Traceback (most recent call last):\n  File "logger/app_log.py", line 19, in log_attempt\n    msg = "Attempt: " + attempt\nTypeError: can only concatenate str (not "int") to str',
        "code_snippet": "def log_attempt(attempt):\n    msg = 'Attempt: ' + attempt\n    return msg"
    },
    {
        "category_name": "Edge Case: Unknown / Low-Similarity Defect",
        "description": "Completely novel hardware device communication timeout",
        "error_message": "CustomHardwareTimeoutException: device /dev/ttyUSB0 failed to respond after 3000ms",
        "stack_trace": 'Traceback (most recent call last):\n  File "driver/serial.py", line 99, in read_packet\n    raise CustomHardwareTimeoutException("Timeout on port /dev/ttyUSB0")\nCustomHardwareTimeoutException: Timeout on port /dev/ttyUSB0',
        "code_snippet": "def read_packet(port):\n    # Hardware driver polling\n    pass"
    },
    {
        "category_name": "Edge Case: Sparse Input (No Traceback, No Code)",
        "description": "User provided only a 3-word error message",
        "error_message": "FileNotFoundError: missing file",
        "stack_trace": "",
        "code_snippet": ""
    }
]

def run_tests():
    classifier = FailureClassifier()
    root_cause_engine = RootCauseDiscoveryEngine()
    extractor = EvidenceExtractor()
    recommender = RecommendationEngine()
    
    print("=" * 80)
    print("TRACEMIND: ROOT-CAUSE DISCOVERY & EVIDENCE EXTRACTION TEST SUITE")
    print("=" * 80)
    
    for idx, test in enumerate(TEST_SCENARIOS, 1):
        print(f"\n[{idx}] SCENARIO: {test['category_name']} — {test['description']}")
        print("-" * 80)
        
        # 1. Evidence Extraction
        evidence = extractor.extract_evidence(
            test["error_message"],
            test["stack_trace"],
            test["code_snippet"]
        )
        print("A. EXTRACTED EVIDENCE:")
        print(f"   * Exception Type:   {evidence['exception_type'] or 'None detected'}")
        print(f"   * Error Detail:     '{evidence['error_detail'] or 'None'}'")
        print(f"   * Culprit Location: {evidence['file_name'] or 'None'}:{evidence['line_number'] or 'None'} (Func: {evidence['function_name'] or 'None'})")
        print(f"   * Tokens Found:     {evidence['extracted_tokens']}")
        print(f"   * Evidence Quality: {evidence['evidence_quality']}")
        if evidence["ast_insights"]:
            print(f"   * AST Insights:     {evidence['ast_insights'][0]}")
            
        # 2. ML Classification
        clf_res = classifier.predict(
            test["error_message"],
            test["stack_trace"],
            test["code_snippet"]
        )
        print(f"\nB. ML FAILURE CLASSIFICATION:")
        print(f"   * Predicted Category: {clf_res['predicted_category']}")
        print(f"   * Model Confidence:   {clf_res['confidence_score'] * 100:.2f}% (Posterior Probability)")
        
        # 3. Root-Cause Discovery & Similarity Search
        rc_res = root_cause_engine.discover_root_causes(
            test["error_message"],
            test["stack_trace"],
            test["code_snippet"],
            top_k=3
        )
        print(f"\nC. ROOT-CAUSE SIMILARITY DISCOVERY (Separate from Classifier Confidence):")
        print(f"   * Status:             {rc_res['status_message']}")
        print(f"   * Max Similarity:     {rc_res['max_similarity'] * 100:.2f}%")
        print(f"   * Is Low Similarity:  {rc_res['is_low_similarity']}")
        print("   * Top 3 Historical Matches:")
        for m_idx, m in enumerate(rc_res["top_matches"], 1):
            print(f"     [{m_idx}] Category: {m['failure_category']} | Similarity: {m['similarity_score'] * 100:.2f}% ({m['similarity_tier']})")
            print(f"         Root Cause:         {m['root_cause']}")
            print(f"         Matching Evidence:  {m['matching_evidence']}")
            print(f"         Recommended Action: {m['recommended_action']}")
            
        # 4. Recommendation & Explanation Synthesis
        rec_res = recommender.generate_recommendation(
            clf_res["predicted_category"],
            clf_res["confidence_score"],
            evidence,
            rc_res["top_matches"]
        )
        print(f"\nD. EXPLANATION & WHY RELEVANT:")
        print(f"   * Diagnosed Root Cause: {rec_res['most_likely_root_cause']}")
        print(f"   * Rationale Summary:\n{rec_res['why_relevant']}")
        if rec_res["uncertainty_warning"]:
            print(f"   * ⚠️ {rec_res['uncertainty_warning']}")
        print(f"   * Debugging Step #1: {rec_res['debugging_steps'][0]}")
        if rec_res["suggested_patch"]:
            print(f"   * Suggested Guard: {rec_res['suggested_patch']['description']}")
        print("=" * 80)

if __name__ == "__main__":
    run_tests()
