from sqlalchemy.orm import Session

from core.sql.orm_models.model_run import ModelRun


def create_model_run(
    db: Session, *, run_name: str, model_type: str,
    dataset_id: int, hyperparameters: str | None = None,
) -> ModelRun:
    run = ModelRun(
        run_name=run_name, model_type=model_type,
        dataset_id=dataset_id, hyperparameters=hyperparameters,
    )
    db.add(run)
    db.flush()
    return run


def get_model_run(db: Session, run_id: int) -> ModelRun | None:
    return db.query(ModelRun).filter(ModelRun.id == run_id).first()


def get_runs_by_dataset(db: Session, dataset_id: int) -> list[ModelRun]:
    return (
        db.query(ModelRun)
        .filter(ModelRun.dataset_id == dataset_id)
        .order_by(ModelRun.created_at.desc())
        .all()
    )


def get_all_model_runs(db: Session) -> list[ModelRun]:
    return db.query(ModelRun).order_by(ModelRun.id).all()


def update_model_run_status(db: Session, run_id: int, status: str,
                            train_score: float | None = None,
                            test_score: float | None = None) -> ModelRun | None:
    run = get_model_run(db, run_id)
    if run is None:
        return None
    run.status = status
    if train_score is not None:
        run.train_score = train_score
    if test_score is not None:
        run.test_score = test_score
    db.flush()
    return run


def delete_model_run(db: Session, run_id: int) -> bool:
    run = get_model_run(db, run_id)
    if run is None:
        return False
    db.delete(run)
    db.flush()
    return True
