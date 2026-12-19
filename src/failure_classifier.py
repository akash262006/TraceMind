"""
TraceMind Failure Classifier Inference Module
Provides high-performance inference for incoming software failures
using the fitted TF-IDF vectorizer and trained Logistic Regression model.
"""

import os
import joblib
import numpy as np
from typing import Dict, Any, Optional
from src.data_preprocessing import combine_diagnostic_fields

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
CLASSIFIER_PATH = os.path.join(MODELS_DIR, "classifier.pkl")

class FailureClassifier:
    """
    Inference engine that wraps vectorization and classification models,
    delivering predicted failure category, confidence score, and full
    probability distribution over all supported defect classes.
    """
    def __init__(self, vectorizer_path: str = VECTORIZER_PATH, classifier_path: str = CLASSIFIER_PATH):
        self.vectorizer_path = vectorizer_path
        self.classifier_path = classifier_path
        self.vectorizer = None
        self.classifier = None
        self._load_models()

    def _load_models(self):
        if not os.path.exists(self.vectorizer_path) or not os.path.exists(self.classifier_path):
            raise FileNotFoundError(
                f"Model artifacts not found. Please train models first using src/train_model.py. "
                f"Expected: {self.vectorizer_path} and {self.classifier_path}"
            )
        self.vectorizer = joblib.load(self.vectorizer_path)
        self.classifier = joblib.load(self.classifier_path)

    def predict(
        self,
        error_message: str,
        stack_trace: str = "",
        code_snippet: str = ""
    ) -> Dict[str, Any]:
        """
        Classifies an input failure based on its error message, stack trace, and code.
        
        Returns:
            dict containing:
                - predicted_category: Most likely failure category
                - confidence_score: Probability score of the top prediction [0.0 - 1.0]
                - class_probabilities: Dictionary mapping all categories to probabilities
        """
        combined_text = combine_diagnostic_fields(error_message, stack_trace, code_snippet)
        if not combined_text.strip():
            return {
                "predicted_category": "Unknown",
                "confidence_score": 0.0,
                "class_probabilities": {}
            }
            
        feature_vector = self.vectorizer.transform([combined_text])
        
        # Predict class and calibrated probabilities
        predicted_class = self.classifier.predict(feature_vector)[0]
        
        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(feature_vector)[0]
            classes = self.classifier.classes_
            prob_dict = {cls: float(prob) for cls, prob in zip(classes, probs)}
            # Sort descending
            prob_dict = dict(sorted(prob_dict.items(), key=lambda item: item[1], reverse=True))
            top_confidence = float(prob_dict.get(predicted_class, np.max(probs)))
        else:
            prob_dict = {predicted_class: 1.0}
            top_confidence = 1.0
            
        return {
            "predicted_category": str(predicted_class),
            "confidence_score": round(top_confidence, 4),
            "class_probabilities": {k: round(v, 4) for k, v in prob_dict.items()}
        }

if __name__ == "__main__":
    clf = FailureClassifier()
    sample = {
        "error_message": "ZeroDivisionError: division by zero",
        "stack_trace": "File app.py, line 10, in compute\n  x / 0",
        "code_snippet": "def compute():\n  return 10 / 0"
    }
    res = clf.predict(**sample)
    print("Inference Test Result:")
    print(f"Predicted Category: {res['predicted_category']}")
    print(f"Confidence Score:   {res['confidence_score'] * 100:.2f}%")
    print(f"Top 3 Probabilities:")
    for k, v in list(res['class_probabilities'].items())[:3]:
        print(f"  {k}: {v * 100:.2f}%")
