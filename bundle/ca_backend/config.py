import os
from pathlib import Path

DEFAULT_CLOUD_DB = str(Path(__file__).resolve().parent.parent / "cricket_db.sqlite")
DATABASE_PATH = os.environ.get("CRICKET_DB_PATH", DEFAULT_CLOUD_DB)

class Config:
    SQLALCHEMY_DATABASE_URI = f"sqlite:///{DATABASE_PATH}"
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev_secret")
