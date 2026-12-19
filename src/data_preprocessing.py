"""
TraceMind Data Preprocessing Module
Handles text cleaning, token preservation for software diagnostics,
feature combination, and stratified train/test data splitting.
"""

import os
import re
import pandas as pd
from typing import Tuple, Optional, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "dataset",
    "software_failures.csv"
)

def clean_code_text(text: Optional[str]) -> str:
    """
    Carefully clean and normalize diagnostic text while preserving critical
    software tokens such as exception types, function signatures, identifiers,
    file extensions, and syntax operators.
    """
    if not text or pd.isna(text):
        return ""
    
    # Standardize string
    cleaned = str(text)
    
    # Replace carriage returns and excessive whitespace while preserving newlines as spaces
    cleaned = re.sub(r'[\r\t]+', ' ', cleaned)
    cleaned = re.sub(r'\n+', ' \n ', cleaned)
    
    # Normalize multiple spaces into single spaces
    cleaned = re.sub(r' {2,}', ' ', cleaned)
    
    return cleaned.strip()

def combine_diagnostic_fields(error_message: str, stack_trace: str, code_snippet: str) -> str:
    """
    Combine textual diagnostic inputs into a unified representation with semantic tags
    allowing TF-IDF n-grams to differentiate between error signatures, trace frames, and code.
    """
    msg_clean = clean_code_text(error_message)
    trace_clean = clean_code_text(stack_trace)
    code_clean = clean_code_text(code_snippet)
    
    parts = []
    if msg_clean:
        parts.append(f"ERROR_MESSAGE: {msg_clean}")
    if trace_clean:
        parts.append(f"STACK_TRACE: {trace_clean}")
    if code_clean:
        parts.append(f"CODE_SNIPPET: {code_clean}")
        
    return " ".join(parts)

def load_dataset(csv_path: str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """
    Load failure dataset, handle missing values, and construct combined features.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
        
    df = pd.read_csv(csv_path)
    
    required_cols = [
        "error_message", "error_type", "stack_trace", 
        "code_snippet", "failure_category", "root_cause", 
        "evidence", "recommendation"
    ]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column in dataset: {col}")
            
    # Fill any null values safely
    df = df.fillna("")
    
    # Construct combined input feature representation
    df["combined_features"] = df.apply(
        lambda row: combine_diagnostic_fields(
            row["error_message"], 
            row["stack_trace"], 
            row["code_snippet"]
        ),
        axis=1
    )
    
    return df

def get_train_test_data(
    csv_path: str = DEFAULT_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.DataFrame]:
    """
    Perform a stratified split of the dataset into training and testing sets,
    preventing data leakage and maintaining class balance across folds.
    """
    df = load_dataset(csv_path)
    
    X = df["combined_features"]
    y = df["failure_category"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )
    
    return X_train, X_test, y_train, y_test, df

def check_data_leakage(
    X_train: pd.Series,
    X_test: pd.Series,
    threshold: float = 0.88
) -> Dict[str, Any]:
    """
    Computes pairwise TF-IDF cosine similarities between all test and train samples
    to detect identical or near-duplicate examples that could cause data leakage.
    """
    # Fit vectorizer only on training set representation
    vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    train_vecs = vec.fit_transform(X_train)
    test_vecs = vec.transform(X_test)
    
    sim_matrix = cosine_similarity(test_vecs, train_vecs)
    
    high_sim_pairs = []
    max_sim = 0.0
    
    for test_idx in range(sim_matrix.shape[0]):
        for train_idx in range(sim_matrix.shape[1]):
            sim = float(sim_matrix[test_idx, train_idx])
            if sim > max_sim:
                max_sim = sim
            if sim >= threshold:
                high_sim_pairs.append({
                    "test_index": int(test_idx),
                    "train_index": int(train_idx),
                    "similarity": round(sim, 4),
                    "test_sample": str(X_test.iloc[test_idx])[:100],
                    "train_sample": str(X_train.iloc[train_idx])[:100]
                })
                
    return {
        "max_pairwise_similarity": round(max_sim, 4),
        "leakage_threshold": threshold,
        "leakage_detected": len(high_sim_pairs) > 0,
        "high_similarity_count": len(high_sim_pairs),
        "flagged_pairs": high_sim_pairs
    }

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, full_df = get_train_test_data()
    print(f"Data preprocessing verified:")
    print(f"  Total records: {len(full_df)}")
    print(f"  Training samples: {len(X_train)} (80%)")
    print(f"  Testing samples:  {len(X_test)} (20%)")
    print(f"  Train class distribution:\n{y_train.value_counts()}")
    print(f"  Test class distribution:\n{y_test.value_counts()}")
    
    leakage_report = check_data_leakage(X_train, X_test, threshold=0.88)
    print(f"\nData Leakage Analysis:")
    print(f"  Max Pairwise Cosine Similarity: {leakage_report['max_pairwise_similarity'] * 100:.2f}%")
    print(f"  Leakage Detected (> 88% sim):   {leakage_report['leakage_detected']}")
