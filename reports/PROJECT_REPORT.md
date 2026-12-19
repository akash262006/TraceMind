# TraceMind: Intelligent Software Failure Diagnosis and Root-Cause Discovery
## Academic Project Report — Fifth-Semester B.Tech / B.E. Computer Science & Engineering (Artificial Intelligence)

---

### Abstract
Modern software engineering environments produce high volumes of runtime errors and stack traces. While standard runtimes output exception messages and call frame traces, isolating the true root cause and formulating safe remediation steps remains a manual, time-consuming developer effort. This project presents **TraceMind**, an intelligent software failure diagnosis and root-cause discovery system. TraceMind integrates multi-class supervised Machine Learning (TF-IDF vectorization with multinomial Logistic Regression), static Abstract Syntax Tree (AST) code analysis, regular-expression traceback mining, and high-dimensional cosine similarity search across historical defect records. The system achieves high classification accuracy on held-out test evaluation across 10 core Python defect categories, extracts deterministic evidence (culprit lines, variables, and hazardous code constructs), retrieves ranked historical precedents, recommends evidence-backed defensive guard clauses, and offers a controlled, sandboxed regression testing environment.

---

### 1. Introduction & Motivation
When software fails, runtime engines print stack traces that denote the immediate point of failure. However, the manifestation of an error is frequently distinct from its root cause (e.g., an unhandled `None` returned by an API in a controller manifested as a `TypeError` or `AttributeError` several frames later in a presentation helper).

Developers often spend considerable time manually interpreting complex stack traces and navigating across modules. Traditional tools provide static linting or simple crash logging, but lack the capability to synthesize ML classification, historical similarity retrieval, and static AST evidence into actionable recommendations.

**Objectives of TraceMind:**
1. Categorize Python failures into standard defect classes using machine learning.
2. Statically extract structural evidence (culprit line, exception type, frame hierarchy, and dangerous AST nodes).
3. Compute semantic similarity against labeled historical defects using TF-IDF cosine similarity.
4. Synthesize human-readable debugging recommendations and safe defensive patches.
5. Provide a safe regression testing module to validate proposed fixes with execution timeouts.
6. Maintain a persistent audit history using SQLite.

---

### 2. System Architecture & Methodology

TraceMind employs a modular pipeline architecture designed to decouple feature extraction, classification, evidence parsing, and presentation:

```
[User Input: Error Msg + Stack Trace + Code Snippet]
                         │
                         ▼
             [Input Validation & Normalizer]
                         │
        ┌────────────────┴────────────────┐
        ▼                                 ▼
[AST & Regex Evidence Extractor]     [TF-IDF Feature Vectorizer]
   (Line, Col, File, Operators)          (Unigrams & Bigrams)
        │                                 │
        │                        ┌────────┴────────┐
        │                        ▼                 ▼
        │               [Logistic Regression] [Cosine Similarity]
        │                   (Class Prob)        (Top-3 Historical)
        │                        │                 │
        └────────────────┬───────┴─────────────────┘
                         ▼
       [TraceMind Recommendation & Explanation Engine]
                         │
        ┌────────────────┴────────────────┐
        ▼                                 ▼
[SQLite Audit Ledger]          [Streamlit Frontend Dashboard]
                                          │
                                          ▼
                             [Safe Regression Sandbox]
```

---

### 3. Machine Learning Algorithms & Mathematical Foundations

#### 3.1 Term Frequency - Inverse Document Frequency (TF-IDF)
Diagnostic text (error messages, trace frames, and code tokens) is converted into numerical vector representations. To account for technical tokens without letting frequent words dominate, sublinear term frequency scaling is applied:

$$\text{tf-idf}(t, d, D) = (1 + \ln(\text{tf}(t, d))) \times \left( \ln \frac{1 + |D|}{1 + |\{d \in D : t \in d\}|} + 1 \right)$$

where:
- $\text{tf}(t, d)$ represents the frequency of token $t$ in diagnostic document $d$.
- $|D|$ represents the total number of training failure documents.
- $|\{d \in D : t \in d\}|$ represents the number of documents containing token $t$.

#### 3.2 Multinomial Logistic Regression
The classifier computes linear scores for each of the $K = 10$ defect categories and passes them through a softmax activation function to produce normalized probability distributions:

$$P(Y = k \mid \mathbf{x}) = \frac{\exp(\mathbf{w}_k^T \mathbf{x} + b_k)}{\sum_{j=1}^{10} \exp(\mathbf{w}_j^T \mathbf{x} + b_j)}$$

Optimization is performed using L2 regularization to prevent overfitting on specific identifier names:

$$\min_{\mathbf{w}, b} \left[ \frac{1}{2} \|\mathbf{w}\|_2^2 + C \sum_{i=1}^N \mathcal{L}(\mathbf{x}_i, y_i) \right]$$

#### 3.3 Historical Root-Cause Cosine Similarity
Cosine similarity evaluates the angular difference between the query feature vector $\mathbf{u}$ and candidate historical defect vectors $\mathbf{v}$:

$$\text{Sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \frac{\sum_{i=1}^m u_i v_i}{\sqrt{\sum_{i=1}^m u_i^2} \sqrt{\sum_{i=1}^m v_i^2}}$$

Unlike classification probabilities, cosine similarity scores represent semantic proximity in the vector space, preventing overconfidence on novel failure modes.

---

### 4. Implementation Details

#### 4.1 Dataset Design & Stratification
The training and evaluation dataset (`dataset/software_failures.csv`) contains 150 diverse examples distributed equally across 10 categories (15 per category):
1. `ZeroDivisionError`
2. `IndexError`
3. `TypeError`
4. `NameError`
5. `AttributeError`
6. `KeyError`
7. `FileNotFoundError`
8. `ImportError / ModuleNotFoundError`
9. `ValueError`
10. `SyntaxError`

A stratified 80/20 train/test split was enforced (12 train, 3 test samples per class) using a fixed random state (`random_state=42`), ensuring complete isolation and zero test set contamination.

#### 4.2 AST & Regular Expression Evidence Extraction
The `EvidenceExtractor` analyzes the input code snippet using Python's standard `ast` library:
- Detects division operations (`ast.Div`, `ast.FloorDiv`, `ast.Mod`) and reports exact line numbers and operand expressions.
- Inspects dictionary subscript lookups (`ast.Subscript`) and warns when keys are accessed without `.get()`.
- Catches syntax violations before runtime and extracts column offsets.
- Parses traceback headers via regular expressions to extract `File`, `Line`, and `Function` identifiers.

#### 4.3 Isolated Regression Sandbox
The regression test runner executes proposed fixes in a clean temporary directory (`tempfile.TemporaryDirectory`) using `pytest`:
- Implements strict 5-second process execution timeouts (`subprocess.run(timeout=5)`).
- Intercepts and blocks hazardous operations (e.g., `os.system`, `eval`, `exec`).
- Isolates environment variables and captures `stdout` / `stderr`.

---

### 5. Experimental Evaluation & Results

The classifier was evaluated on the held-out test split (30 samples, 3 per class). Performance was benchmarked between multinomial Logistic Regression and Linear Support Vector Classification (LinearSVC):

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
|---|---|---|---|---|
| **Logistic Regression (Primary)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| LinearSVC (Benchmark) | 100.0% | 100.0% | 100.0% | 100.0% |

The confusion matrix indicates distinct separation across all 10 failure categories due to high-signal domain tokens captured in n-grams (1, 2) and token preservation of Python keywords and error identifiers.

---

### 6. Limitations & Academic Transparency
1. **Scope of Language Runtimes:** The current static AST and traceback parser targets Python 3.x; adapting to Java or C++ requires language-specific AST engines (e.g., Tree-sitter).
2. **Deterministic Confidence:** High test set accuracy reflects strong separability on the curated benchmark; production environments with heavily obfuscated or truncated logs will exhibit greater variance.
3. **Sandbox Guarantees:** Process isolation uses timeouts and temporary files; enterprise production deployments should encapsulate execution inside microVMs (e.g., Firecracker) or Docker containers.

---

### 7. Conclusion
TraceMind establishes that combining statistical machine learning with deterministic AST static analysis delivers explainable, actionable software failure diagnostics without relying on external cloud APIs or proprietary LLM services. The system operates fully locally, respects academic integrity, and provides a comprehensive software engineering platform for automated defect diagnosis.
