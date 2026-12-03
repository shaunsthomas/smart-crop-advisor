"""
Database Management Module (SQLite).
Stores and retrieves soil consultation history in data/farming_advisor.db.
"""

import os
import sqlite3
from datetime import datetime
import pandas as pd

DB_PATH = os.path.join("data", "farming_advisor.db")


def _get_connection():
    """Ensure the data folder exists and return an SQLite connection."""
    os.makedirs("data", exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    """Create the prediction_history table if it does not already exist."""
    with _get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                nitrogen REAL NOT NULL,
                phosphorus REAL NOT NULL,
                potassium REAL NOT NULL,
                ph REAL NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                moisture REAL NOT NULL,
                rainfall REAL NOT NULL,
                soil_type TEXT NOT NULL,
                state TEXT NOT NULL,
                season TEXT NOT NULL,
                area REAL NOT NULL,
                predicted_crop TEXT NOT NULL,
                recommended_fertilizer TEXT NOT NULL,
                estimated_yield REAL NOT NULL
            )
        """)


def save_prediction(
    nitrogen, phosphorus, potassium, ph,
    temperature, humidity, moisture, rainfall,
    soil_type, state, season, area,
    predicted_crop, recommended_fertilizer, estimated_yield
):
    """Save one consultation record safely using parameterized SQL."""
    init_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _get_connection() as conn:
        conn.execute("""
            INSERT INTO prediction_history (
                timestamp, nitrogen, phosphorus, potassium, ph,
                temperature, humidity, moisture, rainfall,
                soil_type, state, season, area,
                predicted_crop, recommended_fertilizer, estimated_yield
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            now, float(nitrogen), float(phosphorus), float(potassium), float(ph),
            float(temperature), float(humidity), float(moisture), float(rainfall),
            str(soil_type), str(state), str(season), float(area),
            str(predicted_crop), str(recommended_fertilizer), float(estimated_yield)
        ))


def get_history():
    """Return all saved consultation records as a Pandas DataFrame."""
    init_db()
    with _get_connection() as conn:
        return pd.read_sql_query(
            "SELECT * FROM prediction_history ORDER BY id DESC", conn
        )


def clear_history():
    """Delete all saved records from prediction_history."""
    init_db()
    with _get_connection() as conn:
        conn.execute("DELETE FROM prediction_history")
