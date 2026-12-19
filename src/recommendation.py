"""
TraceMind Explanation and Recommendation Engine
Synthesizes ML failure classification, AST/regex evidence, and historical
similarity matches into actionable debugging steps, defensible rationales,
and evidence-based patches without claiming false certainty.
"""

from typing import Dict, Any, List, Optional

CATEGORY_KNOWLEDGE_BASE = {
    "ZeroDivisionError": {
        "title": "Division / Modulo By Zero",
        "description": "An arithmetic operation (/, //, or %) was evaluated with a denominator of zero, which is mathematically undefined.",
        "common_causes": [
            "Empty list or zero element count passed as divisor: len(items) == 0",
            "Baseline or initial comparison metric equals 0.0 in percentage calculation",
            "Identical timestamps producing delta_time = 0.0 in rate calculation",
            "Batch size or pagination size configured as 0"
        ],
        "default_steps": [
            "Inspect the denominator expression identified in the trace.",
            "Add a defensive guard clause before the division (e.g., if divisor == 0: return fallback).",
            "If calculating rates, clamp the elapsed time with max(elapsed, 1e-6) or add epsilon smoothing."
        ]
    },
    "IndexError": {
        "title": "Sequence Index Out of Range",
        "description": "An index was used to access an element of a sequence (list, tuple, string) that is beyond the sequence's valid boundaries.",
        "common_causes": [
            "Off-by-one boundary loop (e.g., range(len(arr) + 1) instead of range(len(arr)))",
            "Attempting to read index [0] or [-1] from an empty list or stripped empty string",
            "Unvalidated command line arguments (sys.argv[1] when no arguments were passed)",
            "Splitting a string on a delimiter that is not present, yielding only 1 element"
        ],
        "default_steps": [
            "Check the length of the collection with len(seq) before indexing.",
            "Use safe slicing (seq[:k]) instead of direct indexing when fetching prefixes.",
            "Use list.pop(0) only after confirming the list is non-empty."
        ]
    },
    "TypeError": {
        "title": "Type Mismatch / Incompatible Operation",
        "description": "An operation or function was applied to an object of inappropriate or mismatched type.",
        "common_causes": [
            "Concatenating a string and a non-string without explicit conversion (e.g., 'ID: ' + 42)",
            "Attempting to subscript or iterate over a NoneType return value (API response or search miss)",
            "Calling a shadowed built-in function that was overwritten by a local variable (e.g., sum = 10)",
            "Using a mutable list as a dictionary key or set item (unhashable type)"
        ],
        "default_steps": [
            "Inspect the runtime types of variables using type(var) or isinstance(var, ExpectedType).",
            "Explicitly cast data types (e.g. str(val), int(val), tuple(lst)).",
            "Check for None returns before subscripting: if data is not None: ...",
            "Avoid variable names that shadow Python built-in functions (sum, list, dict, max)."
        ]
    },
    "NameError": {
        "title": "Undefined Symbol / Variable Reference",
        "description": "A local or global identifier was referenced that has not yet been bound to any value or imported in the current scope.",
        "common_causes": [
            "Spelling mistake / typo in a variable or function name",
            "Missing import statement for standard library or external module (e.g., math, os, pd, np)",
            "Variable assigned only inside an if block or try block that did not execute",
            "Using lowercase 'true' or 'false' instead of Python boolean literals True or False"
        ],
        "default_steps": [
            "Verify the exact spelling of the identifier in the error line against its definition.",
            "Ensure the required module is imported at the top of the file.",
            "Initialize the variable with a default value (e.g., result = None) before conditional blocks."
        ]
    },
    "AttributeError": {
        "title": "Missing Attribute / Invalid Object Method",
        "description": "A property or method was accessed on an object that does not possess that attribute.",
        "common_causes": [
            "Accessing attributes on None (e.g., query result or regex match was None)",
            "Confusing data structures (e.g., calling .keys() or .append() on a wrong collection type)",
            "Deprecated or removed library methods (e.g., time.clock(), DataFrame.append())",
            "Typo in method name (e.g., .strip_whitespace() vs .strip())"
        ],
        "default_steps": [
            "Verify the object is not None before accessing attributes (e.g., if obj is not None:).",
            "Inspect dir(obj) or type(obj) to verify supported methods and attributes.",
            "Check library version release notes for deprecated/removed APIs."
        ]
    },
    "KeyError": {
        "title": "Dictionary / Mapping Key Not Found",
        "description": "A dictionary or mapping was accessed using a key that does not exist in the collection.",
        "common_causes": [
            "Missing key in an external API or JSON payload response",
            "Environment variable not defined in os.environ",
            "Case sensitivity mismatch in header or field names ('User' vs 'user')",
            "Accidental whitespace in dictionary key string ('id ' vs 'id')"
        ],
        "default_steps": [
            "Use dict.get(key, default) instead of direct bracket subscripting dict[key].",
            "Check if key in dict before accessing.",
            "For environment variables, use os.environ.get('KEY', 'default_value')."
        ]
    },
    "FileNotFoundError": {
        "title": "File Or Path Does Not Exist",
        "description": "An attempt was made to open or access a file system path that could not be located.",
        "common_causes": [
            "Relative path resolved against current working directory instead of script directory",
            "Target file or parent directory does not exist prior to read/write",
            "Hardcoded OS-specific path separators or unexpanded user tilde (~)",
            "Typo in filename or missing file extension"
        ],
        "default_steps": [
            "Use pathlib.Path(__file__).parent / 'filename' for paths relative to code.",
            "Create missing directories beforehand using os.makedirs(dir_path, exist_ok=True).",
            "Expand home directories using os.path.expanduser(path)."
        ]
    },
    "ImportError / ModuleNotFoundError": {
        "title": "Module / Dependency Import Failure",
        "description": "Python could not locate the specified module or symbol in sys.path or the active virtual environment.",
        "common_causes": [
            "The library is not installed in the active virtual environment (e.g., requests, pyyaml, scikit-learn)",
            "Local script filename matches library name (e.g., flask.py, random.py) causing circular shadowing",
            "Circular import between modules during module initialization",
            "Relative import attempted with no known parent package"
        ],
        "default_steps": [
            "Install the package using pip in the active environment (e.g., pip install <pkg>).",
            "Ensure no local files or directories share names with standard or third-party packages.",
            "Execute scripts from the project root using python -m package.module."
        ]
    },
    "ValueError": {
        "title": "Invalid Value / Unsuitable Parameter",
        "description": "An argument received the correct type but an illegitimate or incompatible value.",
        "common_causes": [
            "Casting invalid string formats (e.g., int('abc') or float('N/A'))",
            "Mathematical domain error (e.g., math.sqrt(-1) or math.log(0))",
            "Mismatch in sequence unpacking count (expected 3, got 2)",
            "Element not found during list.remove() or str.index()"
        ],
        "default_steps": [
            "Validate string format with str.isdigit() or regex before numeric casting.",
            "Use str.find() instead of str.index() to handle missing substrings safely.",
            "Use flexible unpacking (e.g., a, b, *rest = items) to accommodate varying sequence lengths."
        ]
    },
    "SyntaxError": {
        "title": "Python Syntax / Grammar Violation",
        "description": "The Python parser encountered source code that violates Python language grammatical rules.",
        "common_causes": [
            "Missing colon (:) after if, for, while, def, or class statement",
            "Unclosed parenthesis, bracket, or string literal",
            "Using assignment operator = instead of equality operator == inside an if statement",
            "Positional argument following keyword argument in function call"
        ],
        "default_steps": [
            "Check the line and column indicated by the caret (^) in the syntax error message.",
            "Verify all opening delimiters (, [, {, ' have matching closing delimiters.",
            "Ensure control flow headers (if/for/def) end with a colon (:)."
        ]
    }
}

class RecommendationEngine:
    """
    Synthesizes ML diagnostic findings, AST evidence, and historical knowledge base
    into a structured technical explanation and safe debugging recommendation.
    """
    
    def generate_recommendation(
        self,
        predicted_category: str,
        confidence_score: float,
        evidence: Dict[str, Any],
        top_matches: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Formulate a comprehensive diagnostic explanation and recommendation.
        Displays why each predicted root cause is relevant based on actual extracted evidence.
        """
        kb_entry = CATEGORY_KNOWLEDGE_BASE.get(predicted_category, {
            "title": predicted_category,
            "description": "Software runtime exception identified by TraceMind.",
            "common_causes": ["Unclassified runtime defect."],
            "default_steps": ["Review stack trace and inspect variables at the point of failure."]
        })
        
        # Determine most likely root cause & matching historical precedent
        has_matches = bool(top_matches and len(top_matches) > 0)
        top_similarity = top_matches[0]["similarity_score"] if has_matches else 0.0
        
        if has_matches and top_similarity >= 0.25:
            top_match = top_matches[0]
            most_likely_root_cause = top_match["root_cause"]
            recommended_action = top_match.get("recommended_action", top_match.get("recommendation", ""))
            match_justification = (
                f"Historical retrieval matched prior defect '{top_match['error_message']}' "
                f"with a cosine similarity score of {top_similarity * 100:.1f}% ({top_match.get('similarity_tier', 'Matched')})."
            )
        elif has_matches and top_similarity > 0.0:
            top_match = top_matches[0]
            most_likely_root_cause = top_match["root_cause"]
            recommended_action = top_match.get("recommended_action", top_match.get("recommendation", ""))
            match_justification = (
                f"Historical similarity is relatively weak ({top_similarity * 100:.1f}%). "
                f"Root cause suggestion is based on closest neighbor in corpus."
            )
        else:
            most_likely_root_cause = kb_entry["common_causes"][0] if kb_entry["common_causes"] else "Unknown root cause."
            recommended_action = kb_entry["default_steps"][0] if kb_entry["default_steps"] else "Inspect the stack trace."
            match_justification = "No close historical match found in knowledge base; relying on general category heuristic rules."

        # Rationale synthesis: Explicitly stating WHY this root cause was selected
        why_relevant_reasons = []
        
        # 1. ML classification rationale
        why_relevant_reasons.append(
            f"1. **Classifier Inference**: The supervised ML model classified the defect as `{predicted_category}` "
            f"with a calibrated probability score of {confidence_score * 100:.1f}%."
        )
        
        # 2. Historical similarity rationale
        why_relevant_reasons.append(
            f"2. **Historical Case Retrieval**: {match_justification}"
        )
        
        # 3. Grounded static evidence rationale
        evidence_points = []
        if evidence.get("exception_type"):
            evidence_points.append(f"Runtime exception explicitly identifies `{evidence['exception_type']}`")
        if evidence.get("line_number"):
            loc_str = f"Line {evidence['line_number']}"
            if evidence.get("file_name"):
                loc_str += f" in file `{evidence['file_name']}`"
            if evidence.get("function_name") and evidence["function_name"] != "unknown":
                loc_str += f" (inside function `{evidence['function_name']}()`)"
            evidence_points.append(f"Failure localized to {loc_str}")
        if evidence.get("extracted_tokens"):
            evidence_points.append(f"Identifiers extracted from traceback: {', '.join([repr(t) for t in evidence['extracted_tokens'][:4]])}")
        if evidence.get("ast_insights"):
            for ins in evidence["ast_insights"][:2]:
                evidence_points.append(f"AST static inspection: {ins}")
                
        if evidence_points:
            why_relevant_reasons.append(
                f"3. **Extracted Structural Evidence**:\n" + "\n".join([f"   - {pt}" for pt in evidence_points])
            )
        else:
            why_relevant_reasons.append(
                "3. **Extracted Structural Evidence**: Input did not provide a stack trace or source code for structural AST verification."
            )

        # Construct debugging steps
        steps = list(kb_entry["default_steps"])
        if recommended_action and recommended_action not in steps:
            steps.insert(0, recommended_action)

        # Generate suggested defensive patch if supported by evidence
        suggested_patch = self._generate_suggested_patch(predicted_category, evidence)

        # Uncertainty Assessment
        uncertainty_warning = None
        evidence_quality = evidence.get("evidence_quality", "Unknown")
        if confidence_score < 0.35 or top_similarity < 0.20 or "Low" in evidence_quality:
            uncertainty_warning = (
                "Notice: Diagnostic confidence or historical similarity is low. "
                "The submitted input may contain an unfamiliar error format or insufficient traceback details. "
                "Treat the suggestions above as tentative debugging pointers."
            )

        return {
            "predicted_category": predicted_category,
            "category_title": kb_entry["title"],
            "category_description": kb_entry["description"],
            "most_likely_root_cause": most_likely_root_cause,
            "why_relevant": "\n\n".join(why_relevant_reasons),
            "selection_rationale": f"Predicted {predicted_category} ({confidence_score*100:.1f}% confidence). {match_justification}",
            "debugging_steps": steps,
            "suggested_patch": suggested_patch,
            "uncertainty_warning": uncertainty_warning,
            "evidence_quality": evidence_quality
        }

    def _generate_suggested_patch(
        self,
        category: str,
        evidence: Dict[str, Any]
    ) -> Optional[Dict[str, str]]:
        """
        Generate a safe, evidence-grounded defensive coding pattern.
        """
        tokens = evidence.get("extracted_tokens", [])
        
        if category == "ZeroDivisionError":
            return {
                "description": "Defensive Zero Check / Epsilon Guard",
                "code": "# Option A: Early return on zero denominator\nif divisor == 0:\n    return 0.0\n\n# Option B: Numerical epsilon smoothing\nresult = numerator / (divisor + 1e-12)"
            }
        elif category == "KeyError" and tokens:
            key_name = tokens[-1]
            return {
                "description": f"Safe Dictionary Access for '{key_name}'",
                "code": f"# Retrieve key safely with a default fallback\nvalue = mapping.get('{key_name}', default_value)\n\n# Or verify membership first\nif '{key_name}' in mapping:\n    value = mapping['{key_name}']"
            }
        elif category == "IndexError":
            return {
                "description": "Boundary Validation & Slicing",
                "code": "# Verify non-empty before indexing\nif sequence:\n    first = sequence[0]\n\n# Use safe slicing which handles short lengths without raising IndexError\nsafe_prefix = sequence[:3]"
            }
        elif category == "AttributeError":
            return {
                "description": "None Guard Clause",
                "code": "if target_object is not None:\n    target_object.operation()\nelse:\n    # Handle null state\n    pass"
            }
        elif category == "TypeError":
            return {
                "description": "Explicit Type Validation & Casting",
                "code": "# Validate type before proceeding\nif not isinstance(val, (int, float)):\n    val = int(val)\n\n# Use f-strings for string concatenation\nmessage = f'Result: {val}'"
            }
        elif category == "FileNotFoundError":
            return {
                "description": "Cross-Platform Path Resolution",
                "code": "from pathlib import Path\n\n# Resolve path relative to current script\nfile_path = Path(__file__).parent / 'data.csv'\nif not file_path.exists():\n    raise FileNotFoundError(f'Missing required file: {file_path}')"
            }
        elif category == "ImportError / ModuleNotFoundError" and tokens:
            pkg = tokens[-1]
            return {
                "description": f"Environment Package Installation",
                "code": f"# In your terminal or virtual environment:\npip install {pkg}"
            }
        return None

if __name__ == "__main__":
    recommender = RecommendationEngine()
    test_evidence = {
        "exception_type": "ZeroDivisionError",
        "file_name": "analytics.py",
        "line_number": 42,
        "function_name": "calc_rate",
        "extracted_tokens": ["analytics.py", "count"],
        "ast_insights": ["Division/modulo operation detected: `total / count` (Line 42) - Divisor: `count`"],
        "evidence_quality": "High (Traceback + AST Code Present)"
    }
    test_matches = [{
        "similarity_score": 0.62,
        "similarity_tier": "High Similarity",
        "error_message": "ZeroDivisionError: division by zero in calculate_average",
        "root_cause": "The list of items passed to calculate_average is empty, causing len(items) to be 0, which is used as the divisor.",
        "recommended_action": "Add a guard clause: check if not items: return 0.0 before performing division.",
        "matching_evidence": "Variable count evaluated to 0; divisor expression 'count' in division operation at line 42."
    }]
    
    rec = recommender.generate_recommendation("ZeroDivisionError", 0.42, test_evidence, test_matches)
    print("=" * 68)
    print("Recommendation Engine Test Output")
    print("=" * 68)
    print(f"Title:       {rec['category_title']}")
    print(f"Root Cause:  {rec['most_likely_root_cause']}")
    print(f"\nWhy Relevant:\n{rec['why_relevant']}")
    print("\nDebugging Steps:")
    for s in rec['debugging_steps']:
        print(f"  - {s}")
