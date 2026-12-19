# TraceMind Dataset: Software Failure Diagnosis

## 1. Overview
The **TraceMind Software Failure Dataset** contains 150 meticulously curated Python failure cases distributed equally across 10 primary Python error categories.

## 2. Categories & Distribution (15 samples each = 150 total)
1. `ZeroDivisionError` (15 samples)
2. `IndexError` (15 samples)
3. `TypeError` (15 samples)
4. `NameError` (15 samples)
5. `AttributeError` (15 samples)
6. `KeyError` (15 samples)
7. `FileNotFoundError` (15 samples)
8. `ImportError / ModuleNotFoundError` (15 samples)
9. `ValueError` (15 samples)
10. `SyntaxError` (15 samples)

## 3. Schema Fields
- `error_message`: Canonical exception message raised by the Python runtime with specific context.
- `error_type`: Exact Python exception class.
- `stack_trace`: Formatted traceback with filenames, line numbers, and call frames.
- `code_snippet`: Associated source code reproducing the defect.
- `failure_category`: Target classification label (1 of 10).
- `root_cause`: Technical explanation of why the defect happened.
- `evidence`: AST / token clues (e.g. zero divisor, out-of-bounds index, uninitialized identifier).
- `recommendation`: Concrete debugging action and suggested defensive guard.
- `origin`: Explicit provenance:
  - `real_world_bugsinpy`: Manually curated examples inspired by bug patterns associated with projects represented in BugsInPy. These rows are not claimed to be verbatim BugsInPy records or individually verified benchmark reproductions.
  - `curated_benchmark`: Realistic reproducible bugs derived from Python standard library and common engineering defects.
  - `synthetic_edge_case`: Synthesized grammar and syntax edge cases (e.g. unclosed quotes, duplicate parameters).

## 4. Provenance & Integrity
- The dataset is a small teaching benchmark containing manually curated examples and explicitly labeled synthetic syntax edge cases.
- Rows tagged `real_world_bugsinpy (...)` are pattern-inspired examples, not direct records copied from BugsInPy. The current CSV does not include issue IDs or commit links for row-level provenance.
- Do not describe all 150 rows as real-world production failures.
- Every record has a unique `error_message` and unique `code_snippet`; uniqueness alone does not prove independence of examples.
- A stratified random 80/20 split is used for the reported baseline. Similar examples may still share exception-name and structural cues across splits, so the reported score should be treated as an initial benchmark, not proof of generalization to unseen production bugs.
- Future evaluation should use project-level or bug-family-level splits and externally sourced, traceable test cases.
