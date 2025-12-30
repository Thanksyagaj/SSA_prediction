import pandas as pd
import numpy as np
import re
from sqlalchemy import create_engine, MetaData, Table
from sqlalchemy import create_engine, MetaData, Table, Column, Integer
from sqlalchemy.exc import IntegrityError
from tqdm import tqdm
import sys
import os
from dotenv import load_dotenv
load_dotenv()
mysql_path = os.getenv("SQL_URL")

version = sys.argv[1]
DATABASE_URI = f'{mysql_path}/synthethis_condition_{version}'
engine = create_engine(DATABASE_URI)
metadata = MetaData(bind=engine)

def extract_number(text):
    numbers = re.findall(r'\d+(?:\.\d+)?', text)
    if len(numbers) == 0:
        return np.nan    
    return int(numbers[0])

def convert_cycles(cycle_str):
    if pd.isna(cycle_str):
        return np.nan

    cycle_str = cycle_str.lower()
    times = re.split(r'[;,]\s*', cycle_str)
    total_time = 0

    number_dict = {
        'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9,
        'ten': 10, 'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15, 'sixteen': 16,
        'seventeen': 17, 'eighteen': 18, 'nineteen': 19, 'twenty': 20,
        "once": 1, "twice": 2, "thrice": 3
    }
    

    for t in times:
        t = t.strip()
        if t.endswith("times"):
            t = t[:-5]
        elif t.endswith("time"):
            t = t[:-4]

        value = extract_number(t)
        if pd.isna(value):
            for word, num in number_dict.items():
                if word in t:
                    value = num
                    break
        if pd.isna(value):
            continue
        total_time += value

    if total_time == 0:
        return np.nan

    return total_time

table_name = 'MOF_CentrifugalWashing_merge1'
table = Table(table_name, metadata, autoload_with=engine)

columns_to_add = [
    Column('cycles_value', Integer),
]
updated = False
print(table.columns)
with engine.connect() as conn:
    for column in columns_to_add:
        if column.name not in table.columns:
            updated = True
            try:
                conn.execute(f'ALTER TABLE `{table_name}` ADD COLUMN `{column.name}` INTEGER')
                print(f"Added column: {column.name}")
            except IntegrityError as e:
                print(f"Failed to add column {column.name}: {str(e)}")

if updated:
    metadata = MetaData(bind=engine)
    table = Table(table_name, metadata, autoload_with=engine)

df = pd.read_sql_table(table_name, engine)

df['cycles_value'] = df['cycles'].apply(convert_cycles)

df = df.where(pd.notnull(df), None)

records = []
for row in df.to_dict(orient='records'):
    cleaned_row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
    records.append(cleaned_row)


with engine.connect() as conn:
    for row in tqdm(records):
        stmt = table.update().where(table.c.id == row['id']).values(
            cycles_value=row['cycles_value'],
        )
        conn.execute(stmt)

print("Updated")
