import os, pandas as pd
from typing import List, Dict, Any

SAVE_MODE = os.environ.get("SAVE_MODE", "sqlite").lower()
CSV_PATH = os.environ.get("CSV_PATH", "./material_logs.csv")
SQLITE_PATH = os.environ.get("SQLITE_PATH", "./materials.db")

def save_csv(rows: List[Dict[str, Any]], path: str = CSV_PATH):
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
    return path

def save_sqlite(rows: List[Dict[str, Any]], sqlite_path: str = SQLITE_PATH):
    from sqlalchemy.orm import declarative_base, sessionmaker
    from sqlalchemy import create_engine, Column, Integer, Float, String

    Base = declarative_base()
    engine = create_engine(f"sqlite:///{sqlite_path}", echo=False)
    SessionLocal = sessionmaker(bind=engine)

    class MaterialLog(Base):
        __tablename__ = "material_logs"
        id = Column(Integer, primary_key=True)
        date = Column(String)
        site = Column(String)
        material = Column(String)
        quantity = Column(Float)
        unit = Column(String)
        confidence = Column(Float)
        source_text = Column(String)

    Base.metadata.create_all(engine)
    with SessionLocal() as s:
        for r in rows:
            s.add(MaterialLog(**r))
        s.commit()
    return sqlite_path

def persist_rows(rows: List[Dict[str, Any]]):
    mode = SAVE_MODE
    if mode == "csv":
        path = save_csv(rows)
        return f"Saved to CSV: {path}"
    elif mode == "sqlite":
        path = save_sqlite(rows)
        return f"Saved to SQLite: {path}"
    else:
        return "SAVE_MODE=none (not saved)."
