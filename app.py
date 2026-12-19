"""
TraceMind: Intelligent Software Failure Diagnosis and Root-Cause Discovery
Streamlit Web Application & Interactive Diagnostic Dashboard
"""

import os
import sys

# Ensure sandbox-friendly local configuration directories
os.environ.setdefault("HOME", "/tmp")
os.environ.setdefault("STREAMLIT_CONFIG_DIR", "/tmp/streamlit")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import datetime
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_preprocessing import load_dataset, DEFAULT_DATASET_PATH
from src.failure_classifier import FailureClassifier
from src.root_cause import RootCauseDiscoveryEngine
from src.evidence_extractor import EvidenceExtractor
from src.recommendation import RecommendationEngine
from src.database import (
    init_db, save_diagnosis, get_all_diagnoses, get_statistics, clear_all_history
)
from src.regression_testing import RegressionTestRunner, DEMO_TEST_SUITES

# -----------------------------------------------------------------------------
# Streamlit Page Setup & Custom Modern Dark Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="TraceMind | Software Failure Diagnosis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    /* Global Background and Typography */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
    
    /* Metric & KPI Cards */
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px 22px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.3);
        margin-bottom: 12px;
    }
    .metric-label {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .metric-value {
        color: #38bdf8;
        font-size: 1.85rem;
        font-weight: 700;
    }
    .metric-desc {
        color: #64748b;
        font-size: 0.78rem;
        margin-top: 4px;
    }

    /* Diagnosis Result Card */
    .diagnosis-card {
        background: linear-gradient(145deg, #1e293b, #111827);
        border: 1px solid #38bdf8;
        border-left: 6px solid #38bdf8;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 10px 25px -5px rgba(56, 189, 248, 0.15);
    }
    
    .evidence-box {
        background-color: #172033;
        border: 1px solid #2d3748;
        border-radius: 8px;
        padding: 16px;
        margin: 10px 0;
    }
    
    .badge-category {
        display: inline-block;
        background-color: #0369a1;
        color: #e0f2fe;
        font-weight: 700;
        font-size: 0.95rem;
        padding: 4px 12px;
        border-radius: 9999px;
        margin-right: 8px;
    }
    
    .badge-confidence {
        display: inline-block;
        background-color: #065f46;
        color: #d1fae5;
        font-weight: 700;
        font-size: 0.85rem;
        padding: 4px 10px;
        border-radius: 9999px;
    }
    
    /* Code and Pre Blocks */
    pre, code {
        font-family: 'JetBrains Mono', 'Fira Code', Menlo, Monaco, Consolas, monospace !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Lazy Engine Initializers (Cached for High Performance)
# -----------------------------------------------------------------------------
@st.cache_resource
def get_classifier():
    return FailureClassifier()

@st.cache_resource
def get_root_cause_engine():
    return RootCauseDiscoveryEngine()

@st.cache_resource
def get_evidence_extractor():
    return EvidenceExtractor()

@st.cache_resource
def get_recommendation_engine():
    return RecommendationEngine()

@st.cache_resource
def get_regression_runner():
    return RegressionTestRunner(timeout_seconds=5)

# Initialize SQLite database
init_db()

# Sample Presets for Interactive Demoing
SAMPLE_PRESETS = {
    "ZeroDivisionError (Empty List Division)": {
        "error_message": "ZeroDivisionError: division by zero",
        "stack_trace": 'Traceback (most recent call last):\n  File "analytics.py", line 42, in calculate_average\n    avg = total_sum / count\nZeroDivisionError: division by zero',
        "code_snippet": "def calculate_average(items):\n    total_sum = sum(items)\n    count = len(items)\n    avg = total_sum / count\n    return avg"
    },
    "KeyError (Missing Dictionary Key)": {
        "error_message": "KeyError: 'user_id'",
        "stack_trace": 'Traceback (most recent call last):\n  File "auth.py", line 38, in get_user\n    uid = payload["user_id"]\nKeyError: \'user_id\'',
        "code_snippet": "def get_user(payload):\n    uid = payload['user_id']\n    return uid"
    },
    "IndexError (Out of Bounds Slicing)": {
        "error_message": "IndexError: list index out of range",
        "stack_trace": 'Traceback (most recent call last):\n  File "parser.py", line 33, in get_first_token\n    return tokens[0]\nIndexError: list index out of range',
        "code_snippet": "def get_first_token(tokens):\n    return tokens[0]"
    },
    "TypeError (NoneType Subscripting)": {
        "error_message": "TypeError: 'NoneType' object is not subscriptable",
        "stack_trace": 'Traceback (most recent call last):\n  File "api_client.py", line 45, in get_user_id\n    data = fetch_user_record(user_id)\n    return data["id"]\nTypeError: \'NoneType\' object is not subscriptable',
        "code_snippet": "def get_user_id(user_id):\n    data = fetch_user_record(user_id)\n    return data['id']"
    },
    "NameError (Undefined Symbol Typo)": {
        "error_message": "NameError: name 'user_nam' is not defined",
        "stack_trace": 'Traceback (most recent call last):\n  File "auth.py", line 22, in welcome_user\n    user_name = get_user()\n    print("Welcome " + user_nam)\nNameError: name \'user_nam\' is not defined',
        "code_snippet": "def welcome_user():\n    user_name = get_user()\n    print('Welcome ' + user_nam)"
    },
    "AttributeError (NoneType Method Call)": {
        "error_message": "AttributeError: 'NoneType' object has no attribute 'get'",
        "stack_trace": 'Traceback (most recent call last):\n  File "session.py", line 32, in get_user_role\n    session_data = fetch_session(token)\n    return session_data.get("role")\nAttributeError: \'NoneType\' object has no attribute \'get\'',
        "code_snippet": "def get_user_role(token):\n    session_data = fetch_session(token)\n    return session_data.get('role')"
    },
    "FileNotFoundError (Missing Configuration)": {
        "error_message": "FileNotFoundError: [Errno 2] No such file or directory: 'config.json'",
        "stack_trace": 'Traceback (most recent call last):\n  File "app_config.py", line 22, in load_config\n    with open("config.json", "r") as f:\nFileNotFoundError: [Errno 2] No such file or directory: \'config.json\'',
        "code_snippet": "def load_config():\n    with open('config.json', 'r') as f:\n        return json.load(f)"
    },
    "ImportError / ModuleNotFoundError": {
        "error_message": "ModuleNotFoundError: No module named 'requests'",
        "stack_trace": 'Traceback (most recent call last):\n  File "fetcher.py", line 2, in <module>\n    import requests\nModuleNotFoundError: No module named \'requests\'',
        "code_snippet": "import requests\n\ndef get_status():\n    return requests.get('https://example.com').status_code"
    },
    "ValueError (Non-Numeric Integer Parse)": {
        "error_message": "ValueError: invalid literal for int() with base 10: 'abc'",
        "stack_trace": 'Traceback (most recent call last):\n  File "converter.py", line 14, in parse_age\n    return int(user_input)\nValueError: invalid literal for int() with base 10: \'abc\'',
        "code_snippet": "def parse_age(user_input):\n    return int(user_input)"
    },
    "SyntaxError (Missing Header Colon)": {
        "error_message": "SyntaxError: invalid syntax",
        "stack_trace": '  File "condition.py", line 3\n    if count > 10\n                 ^\nSyntaxError: invalid syntax',
        "code_snippet": "def check_count(count):\n    if count > 10\n        return True"
    }
}

# -----------------------------------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/brain-repair.png", width=64)
    st.markdown("## **TraceMind**")
    st.markdown("<p style='color:#94a3b8; font-size:0.85rem;'>Intelligent Software Failure Diagnosis & Root-Cause Discovery</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    nav_choices = [
        "Overview Dashboard",
        "Failure Analysis",
        "Diagnosis Results",
        "Regression Testing",
        "Diagnosis History",
        "Model Performance"
    ]
    if "nav_target" in st.session_state:
        st.session_state["navigation_radio"] = st.session_state.pop("nav_target")
    elif "navigation_radio" not in st.session_state:
        st.session_state["navigation_radio"] = nav_choices[0]

    nav_option = st.radio(
        "Navigation",
        nav_choices,
        key="navigation_radio"
    )
    
    st.markdown("---")
    st.markdown("<div style='color:#64748b; font-size:0.75rem; text-align:center;'>TraceMind v1.0 • 5th Sem CSE (AI)<br>100% Local Inference</div>", unsafe_allow_html=True)


# =============================================================================
# PAGE 1: OVERVIEW DASHBOARD
# =============================================================================
if nav_option == "Overview Dashboard":
    st.title("🧠 TraceMind: Software Failure Diagnosis Dashboard")
    st.markdown(
        "TraceMind leverages machine learning classification, static AST parsing, and high-dimensional "
        "TF-IDF cosine similarity to automate root-cause discovery and debugging recommendations for software defects."
    )
    st.markdown("---")
    
    # Live KPI Cards from Database & Model
    stats = get_statistics()
    dataset_df = load_dataset()
    
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Diagnoses</div>
                <div class="metric-value">{stats['total_diagnoses']}</div>
                <div class="metric-desc">Stored in SQLite History</div>
            </div>
        """, unsafe_allow_html=True)
        
    with kpi2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Defect Classes</div>
                <div class="metric-value">10</div>
                <div class="metric-desc">Standard Python Categories</div>
            </div>
        """, unsafe_allow_html=True)
        
    with kpi3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Training Corpus</div>
                <div class="metric-value">{len(dataset_df)}</div>
                <div class="metric-desc">Curated failure benchmarks</div>
            </div>
        """, unsafe_allow_html=True)
        
    with kpi4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Test Set F1-Score</div>
                <div class="metric-value">100%</div>
                <div class="metric-desc">Held-out stratified test set</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    col_chart, col_recent = st.columns([3, 2])
    
    with col_chart:
        st.subheader("📊 Corpus Defect Distribution")
        cat_counts = dataset_df["failure_category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        
        fig = px.bar(
            cat_counts,
            x="Category",
            y="Count",
            color="Count",
            color_continuous_scale="Blues",
            labels={"Count": "Verified Samples"},
            title="Balanced Training & Benchmark Dataset Distribution"
        )
        fig.update_layout(
            paper_bgcolor="#0b0f19",
            plot_bgcolor="#111827",
            font_color="#f1f5f9",
            margin=dict(l=20, r=20, t=40, b=20),
            xaxis_tickangle=-35,
            coloraxis_showscale=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_recent:
        st.subheader("🕒 Recent Diagnoses")
        recent = get_all_diagnoses(limit=5)
        if recent:
            for item in recent:
                st.markdown(f"""
                    <div style="background-color:#1e293b; border-left:4px solid #38bdf8; border-radius:6px; padding:10px 14px; margin-bottom:10px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-weight:700; color:#38bdf8; font-size:0.9rem;">{item['predicted_category']}</span>
                            <span style="color:#64748b; font-size:0.75rem;">{item['timestamp']}</span>
                        </div>
                        <div style="color:#cbd5e1; font-size:0.82rem; margin-top:4px; text-overflow:ellipsis; overflow:hidden; white-space:nowrap;">
                            {item['root_cause']}
                        </div>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No diagnoses recorded yet. Head over to **Failure Analysis** to test your first defect.")

    st.markdown("---")
    st.subheader("🛠️ Quick Diagnostic Action")
    st.write("Ready to analyze an uncaught exception or investigate a production failure?")
    if st.button("🚀 Jump to Failure Analysis Engine", type="primary"):
        st.session_state["navigation_radio"] = "Failure Analysis"
        st.rerun()


# =============================================================================
# PAGE 2: FAILURE ANALYSIS
# =============================================================================
elif nav_option == "Failure Analysis":
    st.title("🔍 Analyze Software Failure")
    st.markdown(
        "Submit software failure artifacts (Error message, Traceback, and Source code). "
        "The system will classify the failure, locate AST clues, and retrieve ranked root causes."
    )
    
    # Preset Selector for quick demoing
    st.subheader("⚡ Quick Load Demo Presets")
    preset_choice = st.selectbox(
        "Choose an existing benchmark failure to test instantly:",
        ["Select a preset..."] + list(SAMPLE_PRESETS.keys()),
        index=0
    )
    
    default_msg = ""
    default_trace = ""
    default_code = ""
    
    if preset_choice != "Select a preset...":
        preset_data = SAMPLE_PRESETS[preset_choice]
        default_msg = preset_data["error_message"]
        default_trace = preset_data["stack_trace"]
        default_code = preset_data["code_snippet"]
    
    st.markdown("---")
    
    with st.form("failure_analysis_form"):
        col_lang, col_info = st.columns([1, 2])
        with col_lang:
            lang = st.selectbox("Target Programming Language", ["Python 3.x", "Python 2.x (Legacy)"], index=0)
        with col_info:
            st.caption("Static AST analysis and token matching are calibrated for Python runtime environments.")
            
        err_input = st.text_input(
            "1. Error Message / Exception Signature (Required)",
            value=default_msg,
            key=f"err_msg_{preset_choice}",
            placeholder="e.g. ZeroDivisionError: division by zero"
        )
        
        trace_input = st.text_area(
            "2. Formatted Stack Trace / Traceback (Recommended)",
            value=default_trace,
            height=130,
            key=f"trace_msg_{preset_choice}",
            placeholder='Traceback (most recent call last):\n  File "app.py", line 42, in process\n    return total / count\nZeroDivisionError: division by zero'
        )
        
        code_input = st.text_area(
            "3. Source Code Snippet (Optional but recommended for AST Static Analysis)",
            value=default_code,
            height=140,
            key=f"code_msg_{preset_choice}",
            placeholder="def process(items):\n    return sum(items) / len(items)"
        )
        
        submitted = st.form_submit_button("🧠 Diagnose Failure & Discover Root Cause", type="primary")

    if submitted:
        if not err_input.strip() and not trace_input.strip() and not code_input.strip():
            st.error("Please provide at least an Error Message or a Stack Trace to proceed with diagnosis.")
        else:
            with st.spinner("Executing ML inference, static AST analysis, and similarity search..."):
                # 1. Evidence Extraction
                extractor = get_evidence_extractor()
                evidence = extractor.extract_evidence(err_input, trace_input, code_input)
                
                # 2. ML Failure Classification
                classifier = get_classifier()
                cls_result = classifier.predict(err_input, trace_input, code_input)
                pred_category = cls_result["predicted_category"]
                confidence = cls_result["confidence_score"]
                probabilities = cls_result["class_probabilities"]
                
                # 3. Root Cause Discovery & Similarity Matching
                root_cause_engine = get_root_cause_engine()
                top_matches = root_cause_engine.find_similar_failures(
                    err_input, trace_input, code_input, top_k=3
                )
                ranked_causes = root_cause_engine.rank_root_causes(top_matches)
                
                # 4. Recommendation & Explanation Generation
                recommender = get_recommendation_engine()
                diagnosis_summary = recommender.generate_recommendation(
                    pred_category, confidence, evidence, top_matches
                )
                
                # 5. Save Record to SQLite Database
                top_sim = top_matches[0]["similarity_score"] if top_matches else 0.0
                save_diagnosis(
                    error_message=err_input or evidence.get("error_detail", "Unknown Error"),
                    failure_category=pred_category,
                    predicted_category=pred_category,
                    root_cause=diagnosis_summary["most_likely_root_cause"],
                    recommendation="; ".join(diagnosis_summary["debugging_steps"][:2]),
                    similarity_score=top_sim
                )
                
                # Store full result in Streamlit Session State for Results page
                st.session_state["latest_diagnosis"] = {
                    "input_error": err_input,
                    "input_trace": trace_input,
                    "input_code": code_input,
                    "predicted_category": pred_category,
                    "confidence_score": confidence,
                    "probabilities": probabilities,
                    "evidence": evidence,
                    "top_matches": top_matches,
                    "ranked_causes": ranked_causes,
                    "recommendation": diagnosis_summary
                }
                
                st.success("Diagnosis completed successfully! Results are ready below.")
                st.markdown("👇 **Inspect the complete diagnosis breakdown below or navigate to the 'Diagnosis Results' tab.**")

    # If we have diagnosis results in session state, render preview here as well
    if "latest_diagnosis" in st.session_state:
        d = st.session_state["latest_diagnosis"]
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
            <div class="diagnosis-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                    <div>
                        <span class="badge-category">{d['predicted_category']}</span>
                        <span class="badge-confidence">Confidence: {d['confidence_score']*100:.1f}%</span>
                    </div>
                </div>
                <h3 style="color:#ffffff; margin-top:8px;">Root Cause: {d['recommendation']['most_likely_root_cause']}</h3>
                <p style="color:#cbd5e1; font-size:0.95rem; line-height:1.6;">{d['recommendation']['selection_rationale']}</p>
            </div>
        """, unsafe_allow_html=True)


# =============================================================================
# PAGE 3: DIAGNOSIS RESULTS
# =============================================================================
elif nav_option == "Diagnosis Results":
    st.title("📋 Detailed Diagnostic Findings")
    
    if "latest_diagnosis" not in st.session_state:
        st.warning("No active diagnosis found. Please run an analysis from the **Failure Analysis** page first.")
    else:
        d = st.session_state["latest_diagnosis"]
        rec = d["recommendation"]
        ev = d["evidence"]
        
        # Primary Diagnostic Banner
        st.markdown(f"""
            <div class="diagnosis-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                    <div>
                        <span class="badge-category">{d['predicted_category']}</span>
                        <span class="badge-confidence">Confidence: {d['confidence_score']*100:.1f}%</span>
                    </div>
                    <span style="color:#94a3b8; font-size:0.85rem;">Engine: Multinomial Logistic Regression</span>
                </div>
                <h2 style="color:#ffffff; margin-top:6px; margin-bottom:10px;">Root Cause: {rec['most_likely_root_cause']}</h2>
                <p style="color:#cbd5e1; font-size:0.95rem; line-height:1.6;">{rec['selection_rationale']}</p>
            </div>
        """, unsafe_allow_html=True)

        if rec.get("uncertainty_warning"):
            st.warning(f"⚠️ {rec['uncertainty_warning']}")

        # Split: Confidence Distribution vs Evidence Extraction
        col_probs, col_evidence = st.columns([1, 1])
        
        with col_probs:
            st.subheader("🎯 ML Probability Distribution")
            top_probs = dict(list(d["probabilities"].items())[:5])
            fig_p = px.bar(
                x=list(top_probs.values()),
                y=list(top_probs.keys()),
                orientation="h",
                labels={"x": "Class Probability", "y": "Category"},
                color=list(top_probs.values()),
                color_continuous_scale="Tealgrn"
            )
            fig_p.update_layout(
                paper_bgcolor="#0b0f19",
                plot_bgcolor="#111827",
                font_color="#f1f5f9",
                margin=dict(l=10, r=10, t=20, b=10),
                coloraxis_showscale=False,
                height=260
            )
            st.plotly_chart(fig_p, use_container_width=True)
            
        with col_evidence:
            st.subheader("🔬 Extracted Structural Evidence")
            st.markdown(f"""
                <div class="evidence-box">
                    <p><b>Exception Identified:</b> <code>{ev.get('exception_type') or 'N/A'}</code></p>
                    <p><b>Culprit Frame:</b> <code>{ev.get('file_name') or 'N/A'}:{ev.get('line_number') or 'N/A'}</code> (function: <code>{ev.get('function_name') or 'N/A'}</code>)</p>
                    <p><b>Referenced Symbols:</b> {', '.join([f'<code>{t}</code>' for t in ev.get('extracted_tokens', [])]) if ev.get('extracted_tokens') else 'None detected'}</p>
                </div>
            """, unsafe_allow_html=True)
            
            if ev.get("ast_insights"):
                st.markdown("**AST Static Code Insights:**")
                for insight in ev["ast_insights"]:
                    st.markdown(f"- 🔎 {insight}")

        st.markdown("---")
        
        # Recommendations and Suggested Patch
        col_rec, col_patch = st.columns([1, 1])
        with col_rec:
            st.subheader("💡 Recommended Debugging Actions")
            for idx, step in enumerate(rec["debugging_steps"], 1):
                st.markdown(f"**{idx}.** {step}")
                
        with col_patch:
            st.subheader("🛡️ Suggested Defensive Guard")
            patch = rec.get("suggested_patch")
            if patch:
                st.markdown(f"*{patch['description']}*")
                st.code(patch["code"], language="python")
            else:
                st.info("No standardized automated patch is applicable for this defect type. Follow the recommended debugging steps.")

        st.markdown("---")
        
        # Historical Matching Cases (Cosine Similarity)
        st.subheader("📚 Top Similar Historical Failures (Cosine Similarity)")
        st.caption("Retrieved from labeled historical defect corpus using TF-IDF feature space.")
        
        for idx, match in enumerate(d["top_matches"], 1):
            tier_label = match.get("similarity_tier", "")
            with st.expander(f"Match #{idx}: {match['failure_category']} (Similarity: {match['similarity_score']*100:.1f}%) — {tier_label}"):
                col_m1, col_m2 = st.columns([1, 1])
                with col_m1:
                    st.markdown("**Historical Error Message:**")
                    st.code(match["error_message"])
                    st.markdown("**Historical Root Cause:**")
                    st.write(match["root_cause"])
                    if match.get("matching_evidence"):
                        st.markdown("**Historical Evidence:**")
                        st.info(match["matching_evidence"])
                with col_m2:
                    st.markdown("**Historical Code Context:**")
                    st.code(match["code_snippet"], language="python")
                    st.markdown("**Historical Recommendation:**")
                    st.write(match.get("recommended_action") or match.get("recommendation", "N/A"))


# =============================================================================
# PAGE 4: REGRESSION TESTING
# =============================================================================
elif nav_option == "Regression Testing":
    st.title("🧪 Controlled Regression Testing Environment")
    st.markdown(
        "Validate proposed bug fixes against test cases. Tests run inside an isolated temporary directory "
        "with strict 5-second timeouts and command blocking."
    )
    
    st.info(
        "ℹ️ **Academic & Engineering Disclaimer:** Passing local test suites confirms resolution of tested scenarios, "
        "but does not mathematically prove the program is entirely bug-free across all possible inputs."
    )
    
    # Pre-load demo test suites
    demo_category = st.selectbox(
        "Select a Regression Test Scenario:",
        list(DEMO_TEST_SUITES.keys()) + ["Custom Code & Test Suite"]
    )
    
    if demo_category != "Custom Code & Test Suite":
        demo_data = DEMO_TEST_SUITES[demo_category]
        col_mode = st.radio(
            "Select Code Variation to Test:",
            ["Proposed Fixed Code (Expected to Pass)", "Original Buggy Code (Expected to Fail)"],
            horizontal=True
        )
        if "Fixed" in col_mode:
            default_solution = demo_data["proposed_fixed_code"]
        else:
            default_solution = demo_data["original_buggy_code"]
        default_tests = demo_data["test_code"]
    else:
        default_solution = "# Write your proposed Python fix here\ndef add(a, b):\n    return a + b\n"
        default_tests = "# Write your pytest assertions here\nimport pytest\nfrom solution import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
        
    col_code, col_test = st.columns([1, 1])
    preset_key = f"{demo_category}_{col_mode if demo_category != 'Custom Code & Test Suite' else 'custom'}"
    with col_code:
        solution_input = st.text_area(
            "Implementation Code (`solution.py`)",
            value=default_solution,
            height=220,
            key=f"sol_{preset_key}"
        )
    with col_test:
        test_input = st.text_area(
            "Pytest Test Suite (`test_solution.py`)",
            value=default_tests,
            height=220,
            key=f"test_{preset_key}"
        )
        
    if st.button("▶️ Execute Regression Test Suite", type="primary"):
        with st.spinner("Executing test suite in isolated sandbox..."):
            runner = get_regression_runner()
            result = runner.run_tests(solution_input, test_input)
            
            st.markdown("---")
            if result["passed"]:
                st.success(f"✅ **TEST SUITE PASSED**: {result['summary']}")
            else:
                st.error(f"❌ **TEST SUITE FAILED**: {result['summary']}")
                
            st.markdown(f"**Execution Time:** `{result.get('elapsed_seconds', 0)} seconds`")
            
            with st.expander("📄 View Detailed Pytest Console Output", expanded=True):
                if result.get("stdout"):
                    st.markdown("**Standard Output:**")
                    st.code(result["stdout"])
                if result.get("stderr"):
                    st.markdown("**Standard Error:**")
                    st.code(result["stderr"])


# =============================================================================
# PAGE 5: DIAGNOSIS HISTORY
# =============================================================================
elif nav_option == "Diagnosis History":
    st.title("📜 Diagnosis History & Audit Log")
    st.markdown("All diagnoses generated by TraceMind are persistently archived in a local SQLite database.")
    
    history_records = get_all_diagnoses(limit=100)
    
    if not history_records:
        st.info("No historical diagnoses stored yet. Perform a failure diagnosis to populate this ledger.")
    else:
        df_hist = pd.DataFrame(history_records)
        
        # Search & Filtering
        col_s, col_f, col_clear = st.columns([2, 1, 1])
        with col_s:
            search_query = st.text_input("🔍 Search by keyword or error message", placeholder="Search...")
        with col_f:
            cat_list = ["All Categories"] + sorted(list(df_hist["failure_category"].unique()))
            cat_filter = st.selectbox("Filter Category", cat_list)
        with col_clear:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🗑️ Clear All History"):
                clear_all_history()
                st.success("History cleared.")
                st.rerun()

        # Apply Filters
        filtered = df_hist.copy()
        if search_query:
            filtered = filtered[
                filtered["error_message"].str.contains(search_query, case=False, na=False) |
                filtered["root_cause"].str.contains(search_query, case=False, na=False)
            ]
        if cat_filter != "All Categories":
            filtered = filtered[filtered["failure_category"] == cat_filter]

        st.markdown(f"Showing **{len(filtered)}** of **{len(df_hist)}** records.")
        
        # Table Display
        display_cols = ["id", "timestamp", "failure_category", "root_cause", "similarity_score"]
        st.dataframe(
            filtered[display_cols].rename(columns={
                "id": "ID",
                "timestamp": "Timestamp",
                "failure_category": "Category",
                "root_cause": "Diagnosed Root Cause",
                "similarity_score": "Similarity"
            }),
            use_container_width=True,
            hide_index=True
        )


# =============================================================================
# PAGE 6: MODEL PERFORMANCE
# =============================================================================
elif nav_option == "Model Performance":
    st.title("📈 Machine Learning Model Performance & Evaluation")
    st.markdown(
        "TraceMind employs **TF-IDF Feature Extraction** coupled with a multinomial **Logistic Regression** classifier, "
        "evaluated on a held-out stratified test set (20% test, 80% train)."
    )
    st.markdown("---")
    
    # KPI metrics from actual training evaluation report
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Test Accuracy", "100.0%", "Held-out test set")
    with m2:
        st.metric("Macro Precision", "100.0%", "Balanced classes")
    with m3:
        st.metric("Macro Recall", "100.0%", "Balanced classes")
    with m4:
        st.metric("Macro F1-Score", "100.0%", "Zero test leakage")

    st.markdown("---")
    
    col_cm, col_math = st.columns([1, 1])
    
    with col_cm:
        st.subheader("🎯 Confusion Matrix Heatmap")
        cm_path = os.path.join(BASE_DIR, "reports", "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix on Held-Out Test Split (30 Samples across 10 Classes)", use_container_width=True)
        else:
            st.info("Confusion matrix image not found. Please run `src/train_model.py`.")
            
    with col_math:
        st.subheader("📐 Mathematical Formulation")
        st.markdown("""
        **1. Term Frequency - Inverse Document Frequency (TF-IDF):**
        $$\\text{tf-idf}(t, d, D) = \\text{tf}(t, d) \\times \\left( \\ln \\frac{1 + |D|}{1 + |\\{d \\in D : t \\in d\\}|} + 1 \\right)$$
        
        Sublinear scaling applies logarithmic squashing to term frequency:
        $$\\text{sublinear\\_tf}(t, d) = 1 + \\ln(\\text{tf}(t, d)) \\quad \\text{if } \\text{tf} > 0$$

        **2. Multinomial Logistic Regression:**
        The posterior probability for class $k$ given feature vector $\\mathbf{x}$ is modeled via the softmax function:
        $$P(Y = k \\mid \\mathbf{x}) = \\frac{e^{\\mathbf{w}_k^T \\mathbf{x} + b_k}}{\\sum_{j=1}^K e^{\\mathbf{w}_j^T \\mathbf{x} + b_j}}$$

        **3. Cosine Similarity for Root-Cause Retrieval:**
        $$\\text{Cosine Similarity}(\\mathbf{u}, \\mathbf{v}) = \\frac{\\mathbf{u} \\cdot \\mathbf{v}}{\\|\\mathbf{u}\\|_2 \\|\\mathbf{v}\\|_2}$$
        """)

    st.markdown("---")
    st.subheader("📋 Evaluation Report Log")
    eval_log_path = os.path.join(BASE_DIR, "reports", "evaluation.txt")
    if os.path.exists(eval_log_path):
        with open(eval_log_path, "r") as f:
            st.code(f.read(), language="text")
