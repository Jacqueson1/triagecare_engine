import sqlite3
import os
import pandas as pd

db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'triagecare.db'))
conn = sqlite3.connect(db_path)
df = pd.read_sql_query("SELECT id, full_name, smoking_frequency, chronic_conditions, past_surgeries FROM user_profiles ORDER BY id DESC LIMIT 5", conn)
print(df)
