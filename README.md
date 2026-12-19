# TraceMind: Intelligent Software Failure Diagnosis and Root-Cause Discovery

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E.svg)](https://scikit-learn.org/)
[![Database](https://img.shields.io/badge/Database-SQLite3-003B57.svg)](https://www.sqlite.org/)

---

## 1. Project Overview & Academic Identification

**TraceMind** is an intelligent, evidence-grounded machine learning application engineered to diagnose software runtime defects, analyze tracebacks, extract Abstract Syntax Tree (AST) evidence, discover historical root causes via TF-IDF cosine similarity, and provide concrete debugging recommendations alongside an isolated regression testing sandbox.

- **Project Title:** TraceMind: Intelligent Software Failure Diagnosis and Root-Cause Discovery
- **Academic Scope:** 5th Semester Computer Science and Engineering (Artificial Intelligence) Mini Project
- **Domain:** Machine Learning / Intelligent Software Engineering / Automated Program Debugging
- **Core Principle:** Evidence-based diagnostic suggestions without claiming that predicted causes are mathematically guaranteed.

---

## 2. Key Capabilities

1. **Multi-Class ML Defect Classification:** Identifies 10 core Python failure categories using TF-IDF n-gram vectorization and multinomial Logistic Regression.
2. **Static AST & Regex Evidence Extraction:** Parses Python Abstract Syntax Trees (AST) and stack traces to isolate culprit frames, line numbers, operands, and variables without guessing.
3. **TF-IDF Cosine Similarity Root-Cause Retrieval:** Matches user defects against a verified historical knowledge base to rank the top-3 most similar past failures and their proven fixes.
4. **Actionable Recommendations & Guard Clauses:** Synthesizes category knowledge and extracted tokens into safe defensive coding suggestions (e.g., epsilon smoothing, safe dictionary lookups).
5. **Controlled Regression Testing Sandbox:** Executes proposed fixes against unit tests in isolated temporary environments (`tempfile`) with strict 5-second timeouts and dangerous pattern blocking.
6. **Persistent SQLite Audit Ledger:** Automatically records all diagnostic runs, predicted categories, root causes, and similarity scores.

---

## 3. Supported Failure Categories

The system classifies and diagnoses defects across these 10 Python exception categories:

1. `ZeroDivisionError` (e.g., zero divisor, empty list average, zero elapsed time)
2. `IndexError` (e.g., off-by-one loops, empty list indexing, out-of-bounds slicing)
3. `TypeError` (e.g., string/int concatenation, NoneType subscripting, wrong argument count)
4. `NameError` (e.g., uninitialized variables, identifier typos, missing imports)
5. `AttributeError` (e.g., NoneType attribute lookup, deprecated DataFrame methods, object method typos)
6. `KeyError` (e.g., missing dictionary keys, unconfigured environment variables, header case mismatches)
7. `FileNotFoundError` (e.g., unexpanded tildes, relative path mismatches, missing subdirectories)
8. `ImportError / ModuleNotFoundError` (e.g., uninstalled packages, script shadowing, circular imports)
9. `ValueError` (e.g., invalid literal casts, math domain errors, sequence unpacking mismatches)
10. `SyntaxError` (e.g., missing colons, unclosed delimiters, invalid assignment literals)

---

## 4. System Architecture

```mermaid
flowchart TD
    User([Developer / User]) -->|Inputs: Error Msg, Stack Trace, Code| UI[Streamlit Frontend Dashboard]
    
    subgraph Pipeline["TraceMind Core Diagnostic Pipeline"]
        UI --> Preproc[Text Preprocessing & Token Preservation]
        Preproc --> AST[AST & Regex Evidence Extractor]
        Preproc --> TFIDF[TF-IDF Vectorizer]
        
        TFIDF --> Classifier[Multinomial Logistic Regression]
        TFIDF --> SimEngine[Cosine Similarity Search Engine]
        
        Corpus[(Historical Defect Corpus<br>software_failures.csv)] --> SimEngine
        
        Classifier --> Ranker[Root-Cause & Rationale Synthesizer]
        SimEngine --> Ranker
        AST --> Ranker
        
        Ranker --> RecEngine[Recommendation Engine]
    end
    
    subgraph Persistence["Storage & Sandboxing"]
        RecEngine --> DB[(SQLite Database<br>tracemind.db)]
        RecEngine --> ResultsView[Diagnostic Results UI]
        ResultsView --> Sandbox[Isolated Regression Sandbox<br>tempfile + pytest]
    end
```

---

## 5. Application Diagnostic Workflow

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer
    participant App as Streamlit Dashboard
    participant Evid as Evidence Extractor
    participant ML as ML Classifier
    participant Sim as Root-Cause Engine
    participant Rec as Recommendation Engine
    participant DB as SQLite DB
    participant Test as Regression Sandbox

    Dev->>App: Submits Error Message, Stack Trace, Code
    App->>Evid: Extract Exception, Frame, AST Nodes
    App->>ML: Vectorize (TF-IDF) & Classify (Logistic Regression)
    ML-->>App: Predicted Category + Class Probabilities
    App->>Sim: Compute Cosine Similarity against Corpus
    Sim-->>App: Top 3 Similar Past Defect Cases
    App->>Rec: Synthesize Rationale & Defensive Patch
    Rec-->>App: Diagnosis Summary & Actionable Steps
    App->>DB: Persist Diagnosis Record
    App->>Dev: Display Results & Recommendations
    opt Regression Testing
        Dev->>Test: Run Proposed Fix with Unit Tests
        Test-->>Dev: Pass/Fail Results in Sandbox
    end
```

---

## 6. Directory Structure

```
TraceMind/
├── .gitignore
├── requirements.txt
├── README.md
├── app.py                            # Streamlit multi-page web dashboard
├── dataset/
│   ├── software_failures.csv         # 150 balanced curated failure samples
│   ├── tracemind.db                  # SQLite persistent history database
│   └── README.md                     # Dataset documentation and provenance
├── models/
│   ├── classifier.pkl                # Trained Logistic Regression classifier
│   └── vectorizer.pkl                # Fitted TF-IDF Vectorizer (1-2 n-grams)
├── src/
│   ├── __init__.py
│   ├── prepare_dataset.py            # Dataset curation & validation generator
│   ├── data_preprocessing.py         # Text cleaning, token preservation & split
│   ├── train_model.py                # Model training, benchmarking & report generation
│   ├── failure_classifier.py         # Real-time inference engine
│   ├── root_cause.py                 # Cosine similarity root-cause discovery
│   ├── evidence_extractor.py         # Regex & Python AST static analysis
│   ├── recommendation.py             # Diagnostic explanation & patch synthesis
│   ├── regression_testing.py         # Sandboxed pytest regression runner
│   └── database.py                   # SQLite persistence layer
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py            # Unit tests for preprocessing & ML pipeline
│   ├── test_diagnosis.py             # Unit tests for AST, similarity, DB & sandbox
│   └── test_frontend.py              # End-to-end Streamlit AppTest for all 6 pages
├── demo_regression_testing.py        # Automated regression runner demonstration script
├── verify_unseen_predictions.py      # Verification script on held-out samples
└── reports/
    ├── evaluation.txt                # Precision, recall, f1, classification report
    ├── confusion_matrix.png          # High-resolution confusion matrix heatmap
    └── PROJECT_REPORT.md             # Comprehensive academic project report
```

---

## 7. Mathematical Formulation

### A. TF-IDF Feature Extraction
$$\text{tf-idf}(t, d, D) = \text{tf}(t, d) \times \left( \ln \frac{1 + |D|}{1 + |\{d \in D : t \in d\}|} + 1 \right)$$
With sublinear scaling:
$$\text{sublinear\_tf}(t, d) = 1 + \ln(\text{tf}(t, d)) \quad \text{for } \text{tf} > 0$$

### B. Multinomial Logistic Regression
The probability of failure category $k \in \{1, \dots, 10\}$ given feature vector $\mathbf{x}$ is:
$$P(Y = k \mid \mathbf{x}) = \frac{e^{\mathbf{w}_k^T \mathbf{x} + b_k}}{\sum_{j=1}^{10} e^{\mathbf{w}_j^T \mathbf{x} + b_j}}$$

### C. Cosine Similarity for Historical Retrieval
$$\text{Cosine Similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} = \frac{\sum_{i=1}^m u_i v_i}{\sqrt{\sum_{i=1}^m u_i^2} \sqrt{\sum_{i=1}^m v_i^2}}$$

---

## 8. Installation & Execution Guide

### Step 1: Clone or Navigate to Project
```bash
cd "/Users/akashm/Downloads/TraceMind- Intelligent Software Failure Diagnosis and Root-Cause Discovery"
```

### Step 2: Set up Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Machine Learning Training Pipeline
```bash
python src/train_model.py
```
*Outputs evaluation metrics to `reports/evaluation.txt`, confusion matrix plot to `reports/confusion_matrix.png`, and persisted models to `models/`.*

### Step 5: Run Unit & Frontend Tests
```bash
pytest tests/ -v
```
*(All 16 test cases should pass with 100% success).*

### Step 6: Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Access the dashboard at `http://localhost:8501`.

---

## 9. Dashboard Pages Overview

1. **Overview Dashboard:** High-level KPIs (Total diagnoses, defect classes, F1 score), category distribution chart, and recent audit logs.
2. **Failure Analysis:** Interactive submission form with 10 one-click demo presets for live grading and testing.
3. **Diagnosis Results:** ML predicted class, confidence bar, AST culprit frame breakdown, ranked historical matches, and suggested defensive patches.
4. **Regression Testing:** Interactive sandbox running isolated Pytest suites with pass/fail badges and execution timer.
5. **Diagnosis History:** Searchable, filterable audit ledger backed by SQLite with keyword search.
6. **Model Performance:** Live confusion matrix heatmap, classification report, and mathematical explanations.

---

## 10. Limitations & Future Scope

- **Language Scope:** Currently targeted at Python; future extensions can support Java, Go, and TypeScript tracebacks.
- **Dynamic Tracing:** Currently relies on static AST parsing and text mining; runtime execution tracing (e.g. `sys.settrace`) can be added for deeper variable state inspection.
- **Testing Safety:** Sandboxed regression testing uses subprocess timeouts and temporary directories; containerized execution (Docker) is recommended for public multi-tenant environments.


## Regression execution safety note

The current regression runner uses a temporary working directory, static checks,
and a process timeout. These measures are useful for a classroom demonstration,
but they are **not a hardened security sandbox**. Run only trusted code and
trusted test suites. Do not expose arbitrary uploaded-code execution to other
users. A production deployment should use an OS/container/VM isolation boundary
with restricted filesystem, network, user privileges, and resource limits.
