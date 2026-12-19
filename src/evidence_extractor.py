"""
TraceMind Evidence Extraction Module
Performs multi-stage evidence extraction using Regular Expressions
and Python Abstract Syntax Tree (AST) static analysis to identify
exception signatures, stack trace frames, variable identifiers,
and code patterns without hallucinating missing data.
"""

import ast
import re
from typing import Dict, Any, List, Optional

class EvidenceExtractor:
    """
    Extracts structural evidence from software error messages,
    stack traces, and source code snippets without fabricating data.
    """
    
    # Common Python Exception Pattern: e.g. ZeroDivisionError: division by zero
    EXCEPTION_PATTERN = re.compile(
        r"(?:^|\n)\s*([a-zA-Z_]\w*(?:Error|Exception|Warning|Interrupt)):\s*(.*)",
        re.MULTILINE
    )
    
    # Python Traceback Frame Pattern: File "path/file.py", line 42, in func_name
    FRAME_PATTERN = re.compile(
        r'File "(?P<file>[^"]+)", line (?P<line>\d+)(?:, in (?P<func>[^\n]+))?',
        re.MULTILINE
    )
    
    # Quoted Identifiers Pattern: e.g. 'user_id', "requests", 'NoneType'
    QUOTED_IDENTIFIER_PATTERN = re.compile(r"['\"]([a-zA-Z0-9_\-\.\/]+)['\"]")

    def extract_evidence(
        self,
        error_message: str = "",
        stack_trace: str = "",
        code_snippet: str = ""
    ) -> Dict[str, Any]:
        """
        Extract deterministic evidence from input fields.
        Does NOT invent missing data if inputs lack information.
        """
        evidence: Dict[str, Any] = {
            "exception_type": None,
            "error_detail": None,
            "file_name": None,
            "line_number": None,
            "function_name": None,
            "frames": [],
            "extracted_tokens": [],
            "ast_insights": [],
            "code_constructs": {},
            "summary_clues": [],
            "evidence_quality": "Sufficient"
        }
        
        full_text = f"{error_message}\n{stack_trace}".strip()
        
        # 1. Regex Extraction: Exception Type & Detail
        exc_match = self.EXCEPTION_PATTERN.search(full_text)
        if exc_match:
            evidence["exception_type"] = exc_match.group(1).strip()
            evidence["error_detail"] = exc_match.group(2).strip()
            evidence["summary_clues"].append(
                f"Exception Type Identified: `{evidence['exception_type']}`"
            )
            if evidence["error_detail"]:
                evidence["summary_clues"].append(
                    f"Exception Message Detail: '{evidence['error_detail']}'"
                )
        elif error_message.strip():
            # Fallback if raw unformatted error message provided
            first_line = error_message.strip().split("\n")[0]
            evidence["error_detail"] = first_line
            evidence["summary_clues"].append(f"Unformatted Error String: '{first_line}'")
        else:
            evidence["summary_clues"].append("No explicit error message provided in input.")
            
        # 2. Regex Extraction: Traceback Frames (File, Line, Func)
        frames = []
        for match in self.FRAME_PATTERN.finditer(full_text):
            frame_info = {
                "file": match.group("file"),
                "line": int(match.group("line")),
                "function": match.group("func").strip() if match.group("func") else "unknown"
            }
            frames.append(frame_info)
            
        evidence["frames"] = frames
        if frames:
            # The most recent frame (closest to failure)
            target_frame = frames[-1]
            evidence["file_name"] = target_frame["file"]
            evidence["line_number"] = target_frame["line"]
            evidence["function_name"] = target_frame["function"]
            evidence["summary_clues"].append(
                f"Culprit Frame: `{target_frame['file']}:{target_frame['line']}` in function `{target_frame['function']}()`"
            )
            if len(frames) > 1:
                evidence["summary_clues"].append(
                    f"Call Depth: {len(frames)} stack frame(s) recorded."
                )
        else:
            evidence["summary_clues"].append("No stack trace frames identified in submitted input.")
            
        # 3. Regex Extraction: Quoted tokens (key names, module names, types)
        tokens = set()
        for m in self.QUOTED_IDENTIFIER_PATTERN.finditer(full_text):
            tok = m.group(1).strip()
            if tok and len(tok) < 50:
                tokens.add(tok)
        evidence["extracted_tokens"] = sorted(list(tokens))
        if tokens:
            evidence["summary_clues"].append(
                f"Referenced Symbols/Tokens: {', '.join([repr(t) for t in list(tokens)[:5]])}"
            )

        # 4. AST Static Analysis on Code Snippet (Only if provided)
        if code_snippet and code_snippet.strip():
            ast_results = self._analyze_code_ast(code_snippet.strip())
            evidence["ast_insights"] = ast_results.get("insights", [])
            evidence["code_constructs"] = ast_results.get("constructs", {})
            for insight in ast_results.get("insights", []):
                evidence["summary_clues"].append(f"AST Analysis: {insight}")
        else:
            evidence["summary_clues"].append("No source code snippet provided for static AST analysis.")
            
        # Determine overall evidence quality
        has_exc = bool(evidence["exception_type"])
        has_frame = bool(evidence["file_name"])
        has_code = bool(code_snippet and code_snippet.strip())
        
        if has_exc and has_frame and has_code:
            evidence["evidence_quality"] = "High (Traceback + AST Code Present)"
        elif has_exc or has_frame:
            evidence["evidence_quality"] = "Moderate (Partial Diagnostic Clues)"
        else:
            evidence["evidence_quality"] = "Low / Insufficient (Sparse Input)"
            
        return evidence

    def _analyze_code_ast(self, code: str) -> Dict[str, Any]:
        """
        Analyze code snippet with Python AST to discover dangerous operations
        and structural constructs.
        """
        insights = []
        constructs = {
            "functions": [],
            "divisions": [],
            "subscripts": [],
            "attributes": [],
            "imports": [],
            "is_valid_python_syntax": False
        }
        
        # Attempt AST Parse
        try:
            tree = ast.parse(code)
            constructs["is_valid_python_syntax"] = True
            insights.append("Source code syntax is valid Python 3.")
        except SyntaxError as e:
            constructs["is_valid_python_syntax"] = False
            insights.append(
                f"Syntax validation failed at line {e.lineno}, offset {e.offset}: {e.msg}"
            )
            return {"insights": insights, "constructs": constructs}

        # Inspect AST Nodes
        for node in ast.walk(tree):
            # Function definitions
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                arg_names = [arg.arg for arg in node.args.args]
                constructs["functions"].append({"name": node.name, "args": arg_names, "line": node.lineno})
                
            # Binary operations: Division, Modulo
            elif isinstance(node, ast.BinOp):
                if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                    op_type = "/" if isinstance(node.op, ast.Div) else ("//" if isinstance(node.op, ast.FloorDiv) else "%")
                    right_repr = self._node_to_str(node.right)
                    left_repr = self._node_to_str(node.left)
                    division_desc = f"{left_repr} {op_type} {right_repr} (Line {node.lineno})"
                    constructs["divisions"].append(division_desc)
                    insights.append(f"Division/modulo operation detected: `{division_desc}` - Divisor: `{right_repr}`")
                    
            # Subscript operations (Indexing or Dictionary Key access)
            elif isinstance(node, ast.Subscript):
                target_repr = self._node_to_str(node.value)
                slice_repr = self._node_to_str(node.slice)
                sub_desc = f"{target_repr}[{slice_repr}] (Line {node.lineno})"
                constructs["subscripts"].append(sub_desc)
                insights.append(f"Subscript indexing/key access detected: `{sub_desc}`")
                
            # Attribute lookups (obj.attr)
            elif isinstance(node, ast.Attribute):
                val_repr = self._node_to_str(node.value)
                attr_desc = f"{val_repr}.{node.attr} (Line {node.lineno})"
                constructs["attributes"].append(attr_desc)
                
            # Imports
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    constructs["imports"].append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    constructs["imports"].append(f"{mod}.{alias.name}")
                    
        return {"insights": insights, "constructs": constructs}

    def _node_to_str(self, node: ast.AST) -> str:
        """Helper to convert AST expression nodes to readable strings."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Constant):
            return repr(node.value)
        elif isinstance(node, ast.Attribute):
            return f"{self._node_to_str(node.value)}.{node.attr}"
        elif isinstance(node, ast.Call):
            func_name = self._node_to_str(node.func)
            return f"{func_name}(...)"
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return f"-{self._node_to_str(node.operand)}"
        elif hasattr(ast, "unparse"):
            try:
                return ast.unparse(node)
            except Exception:
                return type(node).__name__
        return type(node).__name__

if __name__ == "__main__":
    extractor = EvidenceExtractor()
    sample_error = "KeyError: 'user_id' in session token payload"
    sample_trace = 'Traceback (most recent call last):\n  File "auth/auth.py", line 42, in get_user\n    uid = payload["user_id"]\nKeyError: \'user_id\''
    sample_code = "def get_user(payload):\n    uid = payload['user_id']\n    return uid"
    
    result = extractor.extract_evidence(sample_error, sample_trace, sample_code)
    print("=" * 60)
    print("Evidence Extraction Test Output")
    print("=" * 60)
    print(f"Exception Type:   {result['exception_type']}")
    print(f"Culprit Location: {result['file_name']}:{result['line_number']} in {result['function_name']}")
    print(f"Quality:          {result['evidence_quality']}")
    print("\nSummary Clues:")
    for clue in result["summary_clues"]:
        print(f"  * {clue}")
