"""
TraceMind Root-Cause Discovery Engine
Uses TF-IDF feature space and Cosine Similarity to compare submitted defects
against historical verified software failures, retrieving and ranking candidate
root causes without conflating similarity with classification probability.
"""

import os
import joblib
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from sklearn.metrics.pairwise import cosine_similarity
from src.data_preprocessing import load_dataset, combine_diagnostic_fields

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "software_failures.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")

# Semantic similarity thresholds
SIMILARITY_HIGH_THRESHOLD = 0.55
SIMILARITY_MODERATE_THRESHOLD = 0.30
SIMILARITY_LOW_THRESHOLD = 0.15

class RootCauseDiscoveryEngine:
    """
    Retrieves and ranks historical failure cases and their underlying root causes
    using high-dimensional TF-IDF cosine similarity.
    """
    def __init__(self, dataset_path: str = DATASET_PATH, vectorizer_path: str = VECTORIZER_PATH):
        self.dataset_path = dataset_path
        self.vectorizer_path = vectorizer_path
        self.df = None
        self.vectorizer = None
        self.corpus_tfidf = None
        self._initialize()

    def _initialize(self):
        # 1. Load historical database
        self.df = load_dataset(self.dataset_path)
        
        # 2. Load trained vectorizer
        if not os.path.exists(self.vectorizer_path):
            raise FileNotFoundError(f"Vectorizer artifact missing at {self.vectorizer_path}")
        self.vectorizer = joblib.load(self.vectorizer_path)
        
        # 3. Vectorize historical failure corpus
        self.corpus_tfidf = self.vectorizer.transform(self.df["combined_features"])

    def discover_root_causes(
        self,
        error_message: str,
        stack_trace: str = "",
        code_snippet: str = "",
        top_k: int = 3,
        category_filter: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Main entry point for root-cause discovery. Compares user defect against the
        historical defect database and returns the top matching failure examples,
        associated root causes, matching evidence, recommended actions, and similarity scores.
        
        Handles empty inputs and low-similarity edge cases gracefully.
        """
        query_text = combine_diagnostic_fields(error_message, stack_trace, code_snippet)
        
        # Edge Case: Completely empty input
        if not query_text.strip():
            return {
                "top_matches": [],
                "ranked_root_causes": [],
                "max_similarity": 0.0,
                "is_low_similarity": True,
                "status_message": "No diagnostic content provided. Please enter an error message, stack trace, or code snippet."
            }

        # Vectorize query using fitted training vocabulary
        query_vec = self.vectorizer.transform([query_text])
        
        # Compute cosine similarity across entire historical dataset
        similarities = cosine_similarity(query_vec, self.corpus_tfidf)[0]
        
        candidates = []
        for idx, sim in enumerate(similarities):
            row = self.df.iloc[idx]
            if category_filter and row["failure_category"] != category_filter:
                continue
                
            sim_score = round(float(sim), 4)
            
            # Determine qualitative tier
            if sim_score >= SIMILARITY_HIGH_THRESHOLD:
                tier = "High Similarity"
            elif sim_score >= SIMILARITY_MODERATE_THRESHOLD:
                tier = "Moderate Similarity"
            else:
                tier = "Low / Weak Similarity"
                
            candidates.append({
                "index": int(idx),
                "failure_category": str(row["failure_category"]),
                "error_type": str(row["error_type"]),
                "error_message": str(row["error_message"]),
                "root_cause": str(row["root_cause"]),
                "matching_evidence": str(row["evidence"]),
                "recommended_action": str(row["recommendation"]),
                "similarity_score": sim_score,
                "similarity_tier": tier,
                "code_snippet": str(row["code_snippet"]),
                "stack_trace": str(row["stack_trace"])
            })
            
        # Sort by similarity score descending
        candidates.sort(key=lambda x: x["similarity_score"], reverse=True)
        top_matches = candidates[:top_k]
        
        max_sim = top_matches[0]["similarity_score"] if top_matches else 0.0
        
        # Evaluate low-similarity / unknown defect scenarios
        is_low_similarity = (max_sim < SIMILARITY_LOW_THRESHOLD)
        if is_low_similarity:
            status_message = (
                f"Notice: The submitted defect shows very low similarity ({max_sim * 100:.1f}%) "
                f"to historical failures in the knowledge base. The matches below are nearest-neighbor "
                f"approximations and may represent an uncommon or novel failure pattern."
            )
        elif max_sim < SIMILARITY_MODERATE_THRESHOLD:
            status_message = (
                f"Moderate-to-low historical match ({max_sim * 100:.1f}%). "
                f"Consider verifying the specific stack trace lines."
            )
        else:
            status_message = (
                f"Strong historical match found ({max_sim * 100:.1f}% similarity). "
                f"Root causes and recommendations are well-supported by historical precedent."
            )

        # Ranked Root Causes summary
        ranked_causes = []
        for rank, match in enumerate(top_matches, 1):
            ranked_causes.append({
                "rank": rank,
                "root_cause": match["root_cause"],
                "matching_evidence": match["matching_evidence"],
                "recommended_action": match["recommended_action"],
                "similarity_score": match["similarity_score"],
                "similarity_tier": match["similarity_tier"],
                "category": match["failure_category"]
            })
            
        return {
            "top_matches": top_matches,
            "ranked_root_causes": ranked_causes,
            "max_similarity": max_sim,
            "is_low_similarity": is_low_similarity,
            "status_message": status_message
        }

    # Backward compatibility alias
    def find_similar_failures(self, error_message: str, stack_trace: str = "", code_snippet: str = "", top_k: int = 3, category_filter: Optional[str] = None):
        res = self.discover_root_causes(error_message, stack_trace, code_snippet, top_k, category_filter)
        return res["top_matches"]

    def rank_root_causes(self, similar_matches: List[Dict[str, Any]]):
        ranked = []
        for rank, match in enumerate(similar_matches, 1):
            ranked.append({
                "rank": rank,
                "root_cause": match.get("root_cause", ""),
                "matching_evidence": match.get("matching_evidence", match.get("evidence", "")),
                "recommended_action": match.get("recommended_action", match.get("recommendation", "")),
                "similarity_score": match.get("similarity_score", 0.0),
                "similarity_tier": match.get("similarity_tier", "Unknown"),
                "category": match.get("failure_category", "")
            })
        return ranked

if __name__ == "__main__":
    engine = RootCauseDiscoveryEngine()
    test_msg = "ZeroDivisionError: division by zero in calculate_average"
    test_trace = 'File "analytics/aggregation.py", line 42, in calculate_average\n  avg = total / count\nZeroDivisionError: division by zero'
    test_code = "def calculate_average(items):\n  return sum(items) / len(items)"
    
    result = engine.discover_root_causes(test_msg, test_trace, test_code, top_k=3)
    print("=" * 68)
    print("TraceMind Root-Cause Discovery Engine Test")
    print("=" * 68)
    print(f"Status: {result['status_message']}")
    print(f"Max Similarity: {result['max_similarity'] * 100:.2f}%\n")
    
    for match in result["top_matches"]:
        print(f"Match [{match['similarity_tier']} - {match['similarity_score'] * 100:.2f}%]")
        print(f"  Category:           {match['failure_category']}")
        print(f"  Root Cause:         {match['root_cause']}")
        print(f"  Matching Evidence:  {match['matching_evidence']}")
        print(f"  Recommended Action: {match['recommended_action']}\n")
