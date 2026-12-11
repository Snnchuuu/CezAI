import sqlalchemy as db
import sqlalchemy.orm as db2
import os

# FIX-PLATE-11: the standard entry point can target an isolated acceptance DB.
DATABASE_URL = os.environ.get("CEZAI_DATABASE_URL", "sqlite:///cezai.db")
engine = db.create_engine(DATABASE_URL,connect_args={"check_same_thread": False})
SessionLocal = db2.sessionmaker(bind=engine)
Base = db2.declarative_base()

def init_db(bind=None):
    from src.database import models
    # Optional bind lets integration tests initialize isolated SQLite databases.
    Base.metadata.create_all(bind=engine if bind is None else bind)

