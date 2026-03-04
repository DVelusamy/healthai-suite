from sqlalchemy.orm import Session

from core.sql.orm_models.metric import Metric


def create_metric(
    db: Session, *, model_run_id: int, metric_name: str,
    metric_value: float, split: str = "test",
) -> Metric:
    metric = Metric(
        model_run_id=model_run_id, metric_name=metric_name,
        metric_value=metric_value, split=split,
    )
    db.add(metric)
    db.flush()
    return metric


def bulk_create_metrics(
    db: Session, model_run_id: int, metrics_dict: dict[str, float],
    split: str = "test",
) -> list[Metric]:
    """Insert multiple metrics at once from a {name: value} dict."""
    created = []
    for name, value in metrics_dict.items():
        m = Metric(
            model_run_id=model_run_id, metric_name=name,
            metric_value=value, split=split,
        )
        db.add(m)
        created.append(m)
    db.flush()
    return created


def get_metrics_for_run(db: Session, model_run_id: int) -> list[Metric]:
    return (
        db.query(Metric)
        .filter(Metric.model_run_id == model_run_id)
        .order_by(Metric.metric_name)
        .all()
    )


def get_all_metrics(db: Session) -> list[Metric]:
    return db.query(Metric).order_by(Metric.id).all()


def delete_metric(db: Session, metric_id: int) -> bool:
    metric = db.query(Metric).filter(Metric.id == metric_id).first()
    if metric is None:
        return False
    db.delete(metric)
    db.flush()
    return True
