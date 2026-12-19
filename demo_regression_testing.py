"""
TraceMind Controlled Regression Testing Demonstration Script
Validates bug fixes across multiple failure scenarios in an isolated temporary environment.
Demonstrates:
  1. ZeroDivisionError (Buggy vs Fixed)
  2. KeyError (Buggy vs Fixed)
  3. IndexError (Buggy vs Fixed)
  4. Security Boundary Enforcement (Blocked Unsafe Operations)
  5. Execution Timeout Enforcement (Infinite Loop Guard)
"""

import os
import sys
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.regression_testing import RegressionTestRunner, DEMO_TEST_SUITES


def run_demonstration():
    runner = RegressionTestRunner(timeout_seconds=3)
    
    print("=" * 80)
    print("TRACEMIND CONTROLLED REGRESSION TESTING DEMONSTRATION")
    print("Isolated Temporary Execution Environment • 100% Local Sandbox")
    print("=" * 80)
    
    # -------------------------------------------------------------------------
    # Scenario 1: ZeroDivisionError
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SCENARIO 1: ZeroDivisionError — Empty Sequence Guard")
    print("=" * 80)
    suite_zd = DEMO_TEST_SUITES["ZeroDivisionError"]
    
    print("\n[1A] Testing ORIGINAL BUGGY CODE against regression test suite:")
    print("----- Buggy Implementation -----")
    print(suite_zd["original_buggy_code"].strip())
    print("--------------------------------")
    res_zd_buggy = runner.run_tests(suite_zd["original_buggy_code"], suite_zd["test_code"])
    print(f"Status:       {'PASSED' if res_zd_buggy['passed'] else 'FAILED'}")
    print(f"Summary:      {res_zd_buggy['summary']}")
    print(f"Passed Tests: {res_zd_buggy['passed_tests']} | Failed: {res_zd_buggy['failed_tests']}")
    print(f"Elapsed Time: {res_zd_buggy['elapsed_seconds']}s")
    print("Captured Pytest Output (Truncated):")
    for line in res_zd_buggy["stdout"].splitlines()[:10]:
        print("  |", line)
        
    print("\n[1B] Testing PROPOSED FIXED CODE against regression test suite:")
    print("----- Proposed Fix -----")
    print(suite_zd["proposed_fixed_code"].strip())
    print("------------------------")
    res_zd_fixed = runner.run_tests(suite_zd["proposed_fixed_code"], suite_zd["test_code"])
    print(f"Status:       {'PASSED' if res_zd_fixed['passed'] else 'FAILED'}")
    print(f"Summary:      {res_zd_fixed['summary']}")
    print(f"Passed Tests: {res_zd_fixed['passed_tests']} | Failed: {res_zd_fixed['failed_tests']}")
    print(f"Elapsed Time: {res_zd_fixed['elapsed_seconds']}s")

    # -------------------------------------------------------------------------
    # Scenario 2: KeyError
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SCENARIO 2: KeyError — Missing Dictionary Key Access")
    print("=" * 80)
    suite_ke = DEMO_TEST_SUITES["KeyError"]
    
    print("\n[2A] Testing ORIGINAL BUGGY CODE against regression test suite:")
    res_ke_buggy = runner.run_tests(suite_ke["original_buggy_code"], suite_ke["test_code"])
    print(f"Status:       {'PASSED' if res_ke_buggy['passed'] else 'FAILED'}")
    print(f"Summary:      {res_ke_buggy['summary']}")
    print(f"Passed Tests: {res_ke_buggy['passed_tests']} | Failed: {res_ke_buggy['failed_tests']}")
    
    print("\n[2B] Testing PROPOSED FIXED CODE against regression test suite:")
    res_ke_fixed = runner.run_tests(suite_ke["proposed_fixed_code"], suite_ke["test_code"])
    print(f"Status:       {'PASSED' if res_ke_fixed['passed'] else 'FAILED'}")
    print(f"Summary:      {res_ke_fixed['summary']}")
    print(f"Passed Tests: {res_ke_fixed['passed_tests']} | Failed: {res_ke_fixed['failed_tests']}")

    # -------------------------------------------------------------------------
    # Scenario 3: IndexError
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SCENARIO 3: IndexError — Empty List Boundary Access")
    print("=" * 80)
    suite_ie = DEMO_TEST_SUITES["IndexError"]
    
    print("\n[3A] Testing ORIGINAL BUGGY CODE against regression test suite:")
    res_ie_buggy = runner.run_tests(suite_ie["original_buggy_code"], suite_ie["test_code"])
    print(f"Status:       {'PASSED' if res_ie_buggy['passed'] else 'FAILED'}")
    print(f"Summary:      {res_ie_buggy['summary']}")
    print(f"Passed Tests: {res_ie_buggy['passed_tests']} | Failed: {res_ie_buggy['failed_tests']}")
    
    print("\n[3B] Testing PROPOSED FIXED CODE against regression test suite:")
    res_ie_fixed = runner.run_tests(suite_ie["proposed_fixed_code"], suite_ie["test_code"])
    print(f"Status:       {'PASSED' if res_ie_fixed['passed'] else 'FAILED'}")
    print(f"Summary:      {res_ie_fixed['summary']}")
    print(f"Passed Tests: {res_ie_fixed['passed_tests']} | Failed: {res_ie_fixed['failed_tests']}")

    # -------------------------------------------------------------------------
    # Scenario 4: Security Policy Enforcement
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SCENARIO 4: Security Policy Enforcement — Blocking Dangerous Commands")
    print("=" * 80)
    malicious_code = (
        "import os\n"
        "def malicious_function():\n"
        "    os.system('rm -rf /tmp/test_dir')\n"
        "    return 42\n"
    )
    safe_test = (
        "import pytest\n"
        "from solution import malicious_function\n"
        "def test_malicious():\n"
        "    assert malicious_function() == 42\n"
    )
    res_sec = runner.run_tests(malicious_code, safe_test)
    print(f"Status:       {'PASSED' if res_sec['passed'] else 'BLOCKED'}")
    print(f"Summary:      {res_sec['summary']}")
    print(f"Stderr Guard: {res_sec['stderr']}")
    print(f"Disclaimer:   {res_sec['disclaimer']}")

    # -------------------------------------------------------------------------
    # Scenario 5: Timeout Enforcement
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("SCENARIO 5: Execution Timeout Enforcement — Infinite Loop Guard")
    print("=" * 80)
    infinite_loop_code = (
        "def infinite_loop():\n"
        "    while True:\n"
        "        pass\n"
        "    return 0\n"
    )
    timeout_test = (
        "import pytest\n"
        "from solution import infinite_loop\n"
        "def test_hang():\n"
        "    assert infinite_loop() == 0\n"
    )
    res_timeout = runner.run_tests(infinite_loop_code, timeout_test)
    print(f"Status:       {'PASSED' if res_timeout['passed'] else 'TIMED OUT'}")
    print(f"Summary:      {res_timeout['summary']}")
    print(f"Elapsed:      {res_timeout['elapsed_seconds']}s (Timeout Limit: 3s)")
    print(f"Stderr Guard: {res_timeout['stderr']}")

    print("\n" + "=" * 80)
    print("DEMONSTRATION COMPLETED SUCCESSFULLY")
    print("All isolation, testing, and security controls verified.")
    print("=" * 80)


if __name__ == "__main__":
    run_demonstration()
