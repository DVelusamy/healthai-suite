from sqlalchemy.orm import Session

from core.sql.orm_models.dataset import Dataset


def create_dataset(db: Session, *, name: str, description: str | None,
                   data_type: str, file_path: str) -> Dataset:
    dataset = Dataset(
        name=name, description=description,
        data_type=data_type, file_path=file_path,
    )
    db.add(dataset)
    db.flush()
    return dataset


def get_dataset(db: Session, dataset_id: int) -> Dataset | None:
    return db.query(Dataset).filter(Dataset.id == dataset_id).first()


def get_dataset_by_name(db: Session, name: str) -> Dataset | None:
    return db.query(Dataset).filter(Dataset.name == name).first()


def get_all_datasets(db: Session) -> list[Dataset]:
    return db.query(Dataset).order_by(Dataset.id).all()


def delete_dataset(db: Session, dataset_id: int) -> bool:
    dataset = get_dataset(db, dataset_id)
    if dataset is None:
        return False
    db.delete(dataset)
    db.flush()
    return True
