from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy.orm import Session

from core.sql.database.database_manager import SessionLocal
from core.commons.logger import get_logger

log = get_logger(__name__)


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session and guarantee cleanup."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        log.exception("Session rolled back due to error.")
        raise
    finally:
        db.close()
