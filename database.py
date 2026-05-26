import sqlite3
from datetime import datetime
import os

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'evaluations.db')

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            question TEXT,
            model_answer TEXT,
            entropy_score REAL,
            consistency_score REAL,
            semantic_variance REAL,
            risk_score REAL,
            risk_level TEXT,
            ground_truth TEXT,
            is_correct INTEGER
        )
    ''')
    conn.commit()
    conn.close()

def log_evaluation(
    question: str, 
    model_answer: str, 
    entropy_score: float, 
    consistency_score: float, 
    semantic_variance: float, 
    risk_score: float, 
    risk_level: str, 
    ground_truth: str = None, 
    is_correct: int = None
):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().isoformat()
    cursor.execute('''
        INSERT INTO evaluations (
            timestamp, question, model_answer, entropy_score, 
            consistency_score, semantic_variance, risk_score, 
            risk_level, ground_truth, is_correct
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        timestamp, question, model_answer, entropy_score, 
        consistency_score, semantic_variance, risk_score, 
        risk_level, ground_truth, is_correct
    ))
    conn.commit()
    conn.close()

def get_all_evaluations():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM evaluations ORDER BY timestamp DESC')
    rows = cursor.fetchall()
    
    # Get column names
    column_names = [description[0] for description in cursor.description]
    
    conn.close()
    
    # Convert to list of dicts
    result = []
    for row in rows:
        result.append(dict(zip(column_names, row)))
    return result
