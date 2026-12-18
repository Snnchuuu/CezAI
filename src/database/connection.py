import sqlalchemy as db
from sqlalchemy import event    #imported the event module from SQLAlchemy to listen for specific events on the database engine, such as connection events, which allows us to set SQLite pragmas when a new connection is established.
import sqlalchemy.orm as db2
import os

# FIX-PLATE-11: the standard entry point can target an isolated acceptance DB.
DATABASE_URL = os.environ.get("CEZAI_DATABASE_URL", "sqlite:///cezai.db")
engine = db.create_engine(DATABASE_URL, connect_args={"check_same_thread": False, "timeout": 10})


@event.listens_for(engine, "connect")
def _set_sqlite_pragmas(dbapi_connection, _connection_record):
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=10000")
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


SessionLocal = db2.sessionmaker(bind=engine)
Base = db2.declarative_base()

def init_db(bind=None):
    from src.database import models
    # Optional bind lets integration tests initialize isolated SQLite databases.
    Base.metadata.create_all(bind=engine if bind is None else bind)

