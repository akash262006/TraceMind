"""
TraceMind Unseen Predictions Verification Script
Tests the trained TF-IDF + Logistic Regression model on completely novel,
previously unseen software failure examples across all 10 defect categories.
"""

import os
import sys

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.failure_classifier import FailureClassifier

# 10 novel, unseen failure cases (not present in the training or test dataset)
UNSEEN_TEST_CASES = [
    {
        "expected": "ZeroDivisionError",
        "description": "Sharpe Ratio calculation with zero standard deviation",
        "error_message": "ZeroDivisionError: float division by zero in sharpe_ratio",
        "stack_trace": 'Traceback (most recent call last):\n  File "finance/risk.py", line 47, in sharpe_ratio\n    return (mean_return - risk_free) / std_dev\nZeroDivisionError: float division by zero',
        "code_snippet": "def sharpe_ratio(returns, risk_free=0.02):\n    mean_return = np.mean(returns)\n    std_dev = np.std(returns)\n    return (mean_return - risk_free) / std_dev"
    },
    {
        "expected": "IndexError",
        "description": "Accessing 5th layer in a 3-layer neural network",
        "error_message": "IndexError: list index out of range in get_layer_weights",
        "stack_trace": 'Traceback (most recent call last):\n  File "nn/model.py", line 83, in get_layer_weights\n    return self.layers[target_idx]\nIndexError: list index out of range',
        "code_snippet": "def get_layer_weights(self, target_idx):\n    return self.layers[target_idx]"
    },
    {
        "expected": "TypeError",
        "description": "Subtracting string from datetime object",
        "error_message": "TypeError: unsupported operand type(s) for -: 'datetime.date' and 'str'",
        "stack_trace": 'Traceback (most recent call last):\n  File "utils/date_diff.py", line 14, in calculate_days\n    delta = current_date - user_input\nTypeError: unsupported operand type(s) for -: \'datetime.date\' and \'str\'',
        "code_snippet": "def calculate_days(current_date, user_input):\n    return (current_date - user_input).days"
    },
    {
        "expected": "NameError",
        "description": "Unbound database connection object referenced",
        "error_message": "NameError: name 'db_connection' is not defined in query_user",
        "stack_trace": 'Traceback (most recent call last):\n  File "services/user.py", line 29, in query_user\n    return db_connection.execute(sql)\nNameError: name \'db_connection\' is not defined',
        "code_snippet": "def query_user(sql):\n    return db_connection.execute(sql)"
    },
    {
        "expected": "AttributeError",
        "description": "Calling cursor() on None returned by connection pool",
        "error_message": "AttributeError: 'NoneType' object has no attribute 'cursor' in pool acquisition",
        "stack_trace": 'Traceback (most recent call last):\n  File "db/pool.py", line 62, in execute_transaction\n    cur = conn.cursor()\nAttributeError: \'NoneType\' object has no attribute \'cursor\'',
        "code_snippet": "def execute_transaction(pool):\n    conn = pool.get_connection()\n    cur = conn.cursor()\n    return cur"
    },
    {
        "expected": "KeyError",
        "description": "Missing 'jwt_secret' in production config map",
        "error_message": "KeyError: 'jwt_secret' in security settings",
        "stack_trace": 'Traceback (most recent call last):\n  File "auth/token.py", line 19, in generate_jwt\n    secret = settings["jwt_secret"]\nKeyError: \'jwt_secret\'',
        "code_snippet": "def generate_jwt(payload, settings):\n    secret = settings['jwt_secret']\n    return encode(payload, secret)"
    },
    {
        "expected": "FileNotFoundError",
        "description": "Missing SSL private key certificate",
        "error_message": "FileNotFoundError: [Errno 2] No such file or directory: 'ssl/private_key.pem'",
        "stack_trace": 'Traceback (most recent call last):\n  File "server/tls.py", line 24, in load_ssl\n    with open("ssl/private_key.pem", "rb") as key_file:\nFileNotFoundError: [Errno 2] No such file or directory: \'ssl/private_key.pem\'',
        "code_snippet": "def load_ssl():\n    with open('ssl/private_key.pem', 'rb') as key_file:\n        return key_file.read()"
    },
    {
        "expected": "ImportError / ModuleNotFoundError",
        "description": "Uninstalled FastAPI framework module",
        "error_message": "ModuleNotFoundError: No module named 'fastapi' in microservice endpoint",
        "stack_trace": 'Traceback (most recent call last):\n  File "service/main.py", line 3, in <module>\n    from fastapi import FastAPI\nModuleNotFoundError: No module named \'fastapi\'',
        "code_snippet": "from fastapi import FastAPI\n\napp = FastAPI()"
    },
    {
        "expected": "ValueError",
        "description": "Unconverted time string remains in strptime parser",
        "error_message": "ValueError: unconverted data remains: ' 12:00:00' in timestamp parser",
        "stack_trace": 'Traceback (most recent call last):\n  File "utils/time_parser.py", line 12, in parse_iso\n    return datetime.strptime(ts, "%Y-%m-%d")\nValueError: unconverted data remains: \' 12:00:00\'',
        "code_snippet": "def parse_iso(ts):\n    return datetime.strptime(ts, '%Y-%m-%d')"
    },
    {
        "expected": "SyntaxError",
        "description": "Missing colon after while loop condition",
        "error_message": "SyntaxError: invalid syntax in while loop condition header",
        "stack_trace": '  File "stream/consumer.py", line 4\n    while is_running\n                    ^\nSyntaxError: invalid syntax',
        "code_snippet": "def poll_events():\n    while is_running\n        fetch()"
    }
]

def verify_all_unseen_cases():
    print("=" * 76)
    print("TraceMind: Verification on Novel, Unseen Test Cases (10 Categories)")
    print("=" * 76)
    
    classifier = FailureClassifier()
    passed = 0
    total = len(UNSEEN_TEST_CASES)
    
    for idx, case in enumerate(UNSEEN_TEST_CASES, 1):
        res = classifier.predict(
            error_message=case["error_message"],
            stack_trace=case["stack_trace"],
            code_snippet=case["code_snippet"]
        )
        
        pred = res["predicted_category"]
        conf = res["confidence_score"]
        expected = case["expected"]
        is_match = (pred == expected)
        
        if is_match:
            passed += 1
            status = "PASS"
        else:
            status = "FAIL"
            
        print(f"[{status}] Test #{idx}: {case['description']}")
        print(f"       Expected:  {expected}")
        print(f"       Predicted: {pred} (Confidence: {conf * 100:.2f}%)")
        print(f"       Top 3 Probabilities:")
        for cat, prob in list(res["class_probabilities"].items())[:3]:
            print(f"         - {cat}: {prob * 100:.2f}%")
        print("-" * 76)
        
    print(f"\nFinal Summary: {passed}/{total} Unseen Cases Correctly Classified ({passed / total * 100:.1f}%)")
    return passed == total

if __name__ == "__main__":
    success = verify_all_unseen_cases()
    sys.exit(0 if success else 1)
