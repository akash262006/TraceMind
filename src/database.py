"""
TraceMind SQLite Database Module
Manages diagnosis history, metric aggregations, and retrieval
for the TraceMind web application and analytics dashboard.
"""

import os
import sqlite3
import datetime
from typing import List, Dict, Any, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "dataset", "tracemind.db")

def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Create a database connection with dictionary-like row access."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def init_db(db_path: str = DB_PATH):
    """Initialize the diagnoses table schema."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS diagnoses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                error_message TEXT NOT NULL,
                failure_category TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                root_cause TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                similarity_score REAL NOT NULL
            )
        """)
        conn.commit()

def save_diagnosis(
    error_message: str,
    failure_category: str,
    predicted_category: str,
    root_cause: str,
    recommendation: str,
    similarity_score: float,
    db_path: str = DB_PATH
) -> int:
    """Save a newly diagnosed defect into SQLite history."""
    init_db(db_path)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO diagnoses (
                timestamp, error_message, failure_category,
                predicted_category, root_cause, recommendation, similarity_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            error_message.strip()[:500],
            failure_category,
            predicted_category,
            root_cause,
            recommendation,
            float(similarity_score)
        ))
        conn.commit()
        return cursor.lastrowid

def get_all_diagnoses(limit: int = 100, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieve historical diagnoses ordered by most recent first."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, timestamp, error_message, failure_category,
                   predicted_category, root_cause, recommendation, similarity_score
            FROM diagnoses
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

def get_statistics(db_path: str = DB_PATH) -> Dict[str, Any]:
    """Retrieve diagnosis aggregate metrics for overview cards."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM diagnoses")
        total = cursor.fetchone()[0]
        
        cursor.execute("""
            SELECT predicted_category, COUNT(*) as cnt
            FROM diagnoses
            GROUP BY predicted_category
            ORDER BY cnt DESC
        """)
        cat_counts = {row["predicted_category"]: row["cnt"] for row in cursor.fetchall()}
        
        cursor.execute("SELECT AVG(similarity_score) FROM diagnoses")
        avg_sim = cursor.fetchone()[0] or 0.0

    return {
        "total_diagnoses": total,
        "category_counts": cat_counts,
        "avg_similarity": round(float(avg_sim), 4)
    }

def clear_all_history(db_path: str = DB_PATH) -> bool:
    """Clear historical diagnosis records."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM diagnoses")
        conn.commit()
        return True

if __name__ == "__main__":
    init_db()
    row_id = save_diagnosis(
        error_message="ZeroDivisionError: division by zero",
        failure_category="ZeroDivisionError",
        predicted_category="ZeroDivisionError",
        root_cause="Divisor evaluated to 0.",
        recommendation="Guard divisor with if divisor != 0.",
        similarity_score=0.88
    )
    print(f"Saved diagnosis record #{row_id}")
    history = get_all_diagnoses(5)
    print(f"Retrieved {len(history)} records from SQLite.")
    stats = get_statistics()
    print(f"Stats: Total={stats['total_diagnoses']}, Categories={stats['category_counts']}")
