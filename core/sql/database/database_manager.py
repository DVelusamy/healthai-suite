from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from core.commons.config import SQLITE_URL
from core.commons.logger import get_logger

log = get_logger(__name__)


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""


engine = create_engine(SQLITE_URL, echo=False, future=True)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def init_db() -> None:
    """Create all tables that don't yet exist."""
    import core.sql.orm_models.dataset  # noqa: F401
    import core.sql.orm_models.metric  # noqa: F401
    import core.sql.orm_models.model_run  # noqa: F401

    Base.metadata.create_all(bind=engine)
    log.info("Database tables created / verified.")
