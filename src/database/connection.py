import sqlalchemy as db
import sqlalchemy.orm as db2

DATABASE_URL = "sqlite:///cezai.db"
engine = db.create_engine(DATABASE_URL,connect_args={"check_same_thread": False})
Session_Local = db2.sessionmaker(bind=engine)
Base = db2.declarative_base()

def init_db():
	Base.metadata.create_all(bind=engine)

