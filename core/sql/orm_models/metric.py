from datetime import datetime

from sqlalchemy import Integer, String, DateTime, ForeignKey, Float
from sqlalchemy.orm import Mapped, mapped_column, relationship

from core.sql.database.database_manager import Base


class Metric(Base):
    __tablename__ = "metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("model_runs.id"), nullable=False,
    )
    metric_name: Mapped[str] = mapped_column(String(128), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    split: Mapped[str] = mapped_column(
        String(32), default="test", nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False,
    )

    model_run = relationship("ModelRun", back_populates="metrics")

    def __repr__(self) -> str:
        return f"<Metric id={self.id} name={self.metric_name!r} value={self.metric_value}>"
