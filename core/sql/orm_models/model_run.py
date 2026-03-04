from datetime import datetime

from sqlalchemy import Integer, String, DateTime, ForeignKey, Text, Float
from sqlalchemy.orm import Mapped, mapped_column, relationship

from core.sql.database.database_manager import Base


class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_name: Mapped[str] = mapped_column(String(256), nullable=False)
    model_type: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("datasets.id"), nullable=False,
    )
    hyperparameters: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), default="pending", nullable=False,
    )
    train_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    test_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False,
    )

    dataset = relationship("Dataset", back_populates="model_runs")
    metrics = relationship("Metric", back_populates="model_run")

    def __repr__(self) -> str:
        return f"<ModelRun id={self.id} name={self.run_name!r} status={self.status!r}>"
