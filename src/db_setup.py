"""
Dataset Download & SQLite Database Setup.

Downloads three HuggingFace datasets about Bangladesh, cleans column names,
sets correct data types, and writes each to a separate SQLite database file.

Usage:
    python -m src.db_setup
"""

import re
import sqlite3

import pandas as pd
from datasets import load_dataset

from src.config import (
    DATA_DIR,
    HOSPITALS_DB,
    HF_HOSPITALS_DATASET,
    HF_INSTITUTIONS_DATASET,
    HF_RESTAURANTS_DATASET,
    INSTITUTIONS_DB,
    RESTAURANTS_DB,
)


def _clean_column_name(name: str) -> str:
    """Convert a raw column name to snake_case.

    Examples:
        'INSTITUTE NAME'  -> 'institute_name'
        'Name (Bangla)'   -> 'name_bangla'
        'City Corporation' -> 'city_corporation'
        'GEOGRPYCAL_STATUS' -> 'geographical_status'
    """
    s = name.strip()
    # Remove parentheses and their content, keeping the word inside
    s = re.sub(r"\((\w+)\)", r"_\1", s)
    # Replace non-alphanumeric chars with underscores
    s = re.sub(r"[^a-zA-Z0-9]", "_", s)
    # Collapse multiple underscores
    s = re.sub(r"_+", "_", s)
    # Strip leading/trailing underscores and lowercase
    s = s.strip("_").lower()
    return s


def _download_and_convert(
    dataset_id: str,
    db_path: str,
    table_name: str,
    column_renames: dict[str, str] | None = None,
) -> int:
    """Download a HuggingFace dataset and save it to a SQLite database.

    Args:
        dataset_id: HuggingFace dataset identifier.
        db_path: Path to the output SQLite database file.
        table_name: Name of the SQL table to create.
        column_renames: Optional explicit column rename mapping (applied after
                        automatic snake_case conversion).

    Returns:
        Number of rows written.
    """
    print(f"  Downloading {dataset_id}...")
    ds = load_dataset(dataset_id, split="train")
    df = ds.to_pandas()

    # Auto-clean column names to snake_case
    df.columns = [_clean_column_name(c) for c in df.columns]

    # Apply any explicit renames
    if column_renames:
        df.rename(columns=column_renames, inplace=True)

    # Write to SQLite
    conn = sqlite3.connect(str(db_path))
    try:
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        row_count = len(df)
        print(f"  ✔ Wrote {row_count:,} rows to {db_path} → table '{table_name}'")
    finally:
        conn.close()

    return row_count


def setup_institutions_db() -> int:
    """Download and create institutions.db."""
    return _download_and_convert(
        dataset_id=HF_INSTITUTIONS_DATASET,
        db_path=str(INSTITUTIONS_DB),
        table_name="institutions",
        column_renames={
            "geogrpycal_status": "geographical_status",
        },
    )


def setup_hospitals_db() -> int:
    """Download and create hospitals.db."""
    return _download_and_convert(
        dataset_id=HF_HOSPITALS_DATASET,
        db_path=str(HOSPITALS_DB),
        table_name="hospitals",
    )


def setup_restaurants_db() -> int:
    """Download and create restaurants.db."""
    return _download_and_convert(
        dataset_id=HF_RESTAURANTS_DATASET,
        db_path=str(RESTAURANTS_DB),
        table_name="restaurants",
    )


def setup_all_databases() -> None:
    """Download all datasets and create all SQLite databases."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Setting up Bangladesh databases...")
    print("=" * 60)

    print("\n[1/3] Institutions")
    setup_institutions_db()

    print("\n[2/3] Hospitals")
    setup_hospitals_db()

    print("\n[3/3] Restaurants")
    setup_restaurants_db()

    print("\n" + "=" * 60)
    print("All databases created successfully!")
    print(f"Location: {DATA_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    setup_all_databases()
