"""
TraceMind Controlled Regression Testing Module
Runs proposed code fixes alongside unit tests in an isolated temporary directory
with execution timeouts and process sandboxing, avoiding arbitrary execution.
"""

import os
import sys
import time
import tempfile
import subprocess
import xml.etree.ElementTree as ET
from typing import Dict, Any, List

# Built-in trusted regression test suites for demo purposes
DEMO_TEST_SUITES = {
    "ZeroDivisionError": {
        "title": "Division Guard Regression Test",
        "original_buggy_code": (
            "def calculate_average(items):\n"
            "    # BUG: Fails when items list is empty\n"
            "    total = sum(items)\n"
            "    count = len(items)\n"
            "    return total / count\n"
        ),
        "proposed_fixed_code": (
            "def calculate_average(items):\n"
            "    # Guard against empty sequence\n"
            "    if not items:\n"
            "        return 0.0\n"
            "    return sum(items) / len(items)\n"
        ),
        "test_code": (
            "import pytest\n"
            "from solution import calculate_average\n\n"
            "def test_normal_list():\n"
            "    assert calculate_average([10, 20, 30]) == 20.0\n\n"
            "def test_empty_list_regression():\n"
            "    # Validates that empty list returns 0.0 without ZeroDivisionError\n"
            "    assert calculate_average([]) == 0.0\n\n"
            "def test_single_element():\n"
            "    assert calculate_average([5]) == 5.0\n"
        )
    },
    "KeyError": {
        "title": "Safe Key Lookup Regression Test",
        "original_buggy_code": (
            "def get_user_id(payload):\n"
            "    # BUG: Raises KeyError when 'user_id' key is missing\n"
            "    return payload['user_id']\n"
        ),
        "proposed_fixed_code": (
            "def get_user_id(payload):\n"
            "    # Safe retrieval with fallback default\n"
            "    return payload.get('user_id', None)\n"
        ),
        "test_code": (
            "import pytest\n"
            "from solution import get_user_id\n\n"
            "def test_existing_key():\n"
            "    assert get_user_id({'user_id': 101, 'role': 'admin'}) == 101\n\n"
            "def test_missing_key_regression():\n"
            "    # Regression check: missing key should return None, not raise KeyError\n"
            "    assert get_user_id({}) is None\n"
        )
    },
    "IndexError": {
        "title": "Safe List Access Regression Test",
        "original_buggy_code": (
            "def get_first_token(tokens):\n"
            "    # BUG: Raises IndexError if tokens is empty\n"
            "    return tokens[0]\n"
        ),
        "proposed_fixed_code": (
            "def get_first_token(tokens):\n"
            "    # Validate sequence presence before indexing\n"
            "    if not tokens:\n"
            "        return None\n"
            "    return tokens[0]\n"
        ),
        "test_code": (
            "import pytest\n"
            "from solution import get_first_token\n\n"
            "def test_non_empty():\n"
            "    assert get_first_token(['apple', 'banana']) == 'apple'\n\n"
            "def test_empty_regression():\n"
            "    assert get_first_token([]) is None\n"
        )
    }
}

class RegressionTestRunner:
    """
    Executes Python solutions against regression test suites within an isolated
    temporary directory under strict wall-clock timeout constraints.
    """
    
    # Block obviously destructive system command patterns
    DANGEROUS_PATTERNS = [
        "os.system", "shutil.rmtree", "subprocess.Popen",
        "__import__('os').system", "eval(", "exec("
    ]

    def __init__(self, timeout_seconds: int = 20):
        self.timeout_seconds = timeout_seconds

    def run_tests(
        self,
        solution_code: str,
        test_code: str
    ) -> Dict[str, Any]:
        """
        Execute pytest in a restricted temporary directory.
        """
        # 1. Static security check
        combined = f"{solution_code}\n{test_code}"
        for pattern in self.DANGEROUS_PATTERNS:
            if pattern in combined:
                return {
                    "passed": False,
                    "total_tests": 0,
                    "passed_tests": 0,
                    "failed_tests": 0,
                    "timed_out": False,
                    "stdout": "",
                    "stderr": f"Security restriction: Detected potentially unsafe construct `{pattern}`.",
                    "summary": "Execution aborted due to security policy.",
                    "disclaimer": "Static pattern checks are not a security boundary. Run only trusted code; use a container or VM for untrusted code."
                }

        start_time = time.time()
        
        # 2. Setup isolated temporary directory
        with tempfile.TemporaryDirectory() as temp_dir:
            sol_path = os.path.join(temp_dir, "solution.py")
            test_path = os.path.join(temp_dir, "test_solution.py")
            
            with open(sol_path, "w", encoding="utf-8") as f:
                f.write(solution_code)
                
            with open(test_path, "w", encoding="utf-8") as f:
                f.write(test_code)

            # 3. Execute Pytest as subprocess with timeout
            cmd = [
                sys.executable, "-m", "pytest",
                test_path,
                "-v",
                "--tb=short",
                "--color=no",
                f"--junitxml={os.path.join(temp_dir, 'pytest-results.xml')}"
            ]
            
            try:
                env = os.environ.copy()
                env["PYTHONPATH"] = temp_dir
                env["MPLCONFIGDIR"] = "/tmp/matplotlib"
                
                proc = subprocess.run(
                    cmd,
                    cwd=temp_dir,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    env=env
                )
                
                elapsed = round(time.time() - start_time, 2)
                stdout = proc.stdout
                stderr = proc.stderr
                return_code = proc.returncode
                
                # Pytest exit codes: 0 = All passed, 1 = Tests failed, 2 = Interrupted, 3 = Internal error, 4 = Usage error, 5 = No tests collected
                is_passed = (return_code == 0)
                
                # Parse test counts from machine-readable JUnit XML rather than
                # terminal text, which may contain ANSI color codes.
                passed_count = 0
                failed_count = 0
                xml_path = os.path.join(temp_dir, "pytest-results.xml")
                if os.path.exists(xml_path):
                    try:
                        root = ET.parse(xml_path).getroot()
                        suites = [root] if root.tag == "testsuite" else list(root.findall(".//testsuite"))
                        for suite in suites:
                            failures = int(suite.attrib.get("failures", 0))
                            errors = int(suite.attrib.get("errors", 0))
                            skipped = int(suite.attrib.get("skipped", 0))
                            tests = int(suite.attrib.get("tests", 0))
                            failed_count += failures + errors
                            passed_count += max(0, tests - failures - errors - skipped)
                    except (ET.ParseError, ValueError):
                        passed_count = 0
                        failed_count = 0
                total_tests = passed_count + failed_count

                if is_passed:
                    summary = f"All {passed_count} regression test(s) PASSED in {elapsed}s."
                else:
                    summary = f"Regression tests FAILED: {failed_count} failure(s), {passed_count} passed in {elapsed}s."
                    
                return {
                    "passed": is_passed,
                    "total_tests": max(total_tests, 1 if not is_passed else 0),
                    "passed_tests": passed_count,
                    "failed_tests": failed_count,
                    "timed_out": False,
                    "elapsed_seconds": elapsed,
                    "stdout": stdout,
                    "stderr": stderr,
                    "summary": summary,
                    "disclaimer": "This runner uses a temporary working directory and timeout, not a hardened OS sandbox. Run only trusted code. Passing tests validates only these specific regression scenarios."
                }
                
            except subprocess.TimeoutExpired:
                return {
                    "passed": False,
                    "total_tests": 0,
                    "passed_tests": 0,
                    "failed_tests": 0,
                    "timed_out": True,
                    "elapsed_seconds": self.timeout_seconds,
                    "stdout": "",
                    "stderr": f"Execution timed out after {self.timeout_seconds} seconds. Possible infinite loop.",
                    "summary": f"Execution Timed Out (> {self.timeout_seconds}s).",
                    "disclaimer": "The process timed out. A timeout and temporary directory are not a hardened sandbox; run only trusted code."
                }
            except Exception as e:
                return {
                    "passed": False,
                    "total_tests": 0,
                    "passed_tests": 0,
                    "failed_tests": 0,
                    "timed_out": False,
                    "stdout": "",
                    "stderr": str(e),
                    "summary": f"Execution error: {type(e).__name__}",
                    "disclaimer": "Unexpected execution failure in test runner."
                }

if __name__ == "__main__":
    runner = RegressionTestRunner()
    demo = DEMO_TEST_SUITES["ZeroDivisionError"]
    
    print("Testing Buggy Code (Expected Failure):")
    res_buggy = runner.run_tests(demo["original_buggy_code"], demo["test_code"])
    print(f"Status: {res_buggy['summary']}")
    print(f"Passed: {res_buggy['passed']}")
    
    print("\nTesting Fixed Code (Expected Success):")
    res_fixed = runner.run_tests(demo["proposed_fixed_code"], demo["test_code"])
    print(f"Status: {res_fixed['summary']}")
    print(f"Passed: {res_fixed['passed']}")
