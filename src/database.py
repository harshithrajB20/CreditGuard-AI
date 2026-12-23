
from pathlib import Path
import os
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# MySQL configuration
database_url = URL.create(
    drivername="mysql+pymysql",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=int(os.getenv("DB_PORT", "3306")),
    database=os.getenv("DB_NAME")
)

engine = create_engine(database_url)

# Test connection
with engine.connect() as connection:
    connection.execute(text("SELECT 1"))
    print("MySQL connected successfully!")

# Load cleaned customer data
DATA_PATH = BASE_DIR / "data" / "cleaned_credit_data.csv"

df = pd.read_csv(DATA_PATH)

# Upload records into MySQL
df.to_sql(
    name="credit_customers",
    con=engine,
    if_exists="replace",
    index=False,
    chunksize=1000
)

print("Customer data uploaded successfully!")

# Verify imported records
with engine.connect() as connection:
    result = connection.execute(
        text("SELECT COUNT(*) FROM credit_customers")
    )
    print("Total database records:", result.scalar())

engine.dispose()

print("Database integration completed!")
