import gzip
import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from core.commons.logger import get_logger

log = get_logger(__name__)


# ── streaming helper ───────────────────────────────────────────────────

def stream_ndjson(path: str | Path) -> Iterator[dict]:
    """Read a .ndjson.gz file line by line, yielding parsed JSON dicts."""
    path = Path(path)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ── resource extractors ───────────────────────────────────────────────

def extract_patients(fhir_dir: str | Path, out_dir: str | Path) -> int:
    """Parse MimicPatient.ndjson.gz -> patients.csv."""
    fhir_dir, out_dir = Path(fhir_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for rec in stream_ndjson(fhir_dir / "MimicPatient.ndjson.gz"):
        rows.append({
            "id": rec.get("id"),
            "gender": rec.get("gender"),
            "birthDate": rec.get("birthDate"),
            "maritalStatus": (
                rec.get("maritalStatus", {})
                .get("coding", [{}])[0]
                .get("code")
            ),
            "language": (
                rec.get("communication", [{}])[0]
                .get("language", {})
                .get("coding", [{}])[0]
                .get("code")
            ),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "patients.csv", index=False)
    log.info("Extracted %d patients", len(df))
    return len(df)


def extract_encounters(fhir_dir: str | Path, out_dir: str | Path) -> int:
    """Parse MimicEncounter.ndjson.gz -> encounters.csv."""
    fhir_dir, out_dir = Path(fhir_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for rec in stream_ndjson(fhir_dir / "MimicEncounter.ndjson.gz"):
        subject_ref = rec.get("subject", {}).get("reference", "")
        patient_id = subject_ref.split("/")[-1] if "/" in subject_ref else subject_ref

        class_info = rec.get("class", {})
        period = rec.get("period", {})

        rows.append({
            "id": rec.get("id"),
            "patient_id": patient_id,
            "status": rec.get("status"),
            "class": class_info.get("code"),
            "period_start": period.get("start"),
            "period_end": period.get("end"),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "encounters.csv", index=False)
    log.info("Extracted %d encounters", len(df))
    return len(df)


def extract_observations(fhir_dir: str | Path, out_dir: str | Path) -> int:
    """Parse MimicObservationOutputevents.ndjson.gz -> observations.csv."""
    fhir_dir, out_dir = Path(fhir_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for rec in stream_ndjson(fhir_dir / "MimicObservationOutputevents.ndjson.gz"):
        subject_ref = rec.get("subject", {}).get("reference", "")
        patient_id = subject_ref.split("/")[-1] if "/" in subject_ref else subject_ref

        encounter_ref = rec.get("encounter", {}).get("reference", "")
        encounter_id = encounter_ref.split("/")[-1] if "/" in encounter_ref else encounter_ref

        coding = rec.get("code", {}).get("coding", [{}])[0]
        vq = rec.get("valueQuantity", {})

        rows.append({
            "id": rec.get("id"),
            "patient_id": patient_id,
            "encounter_id": encounter_id,
            "code": coding.get("code"),
            "display": coding.get("display"),
            "value": vq.get("value") if vq else None,
            "unit": vq.get("unit") if vq else None,
            "effectiveDateTime": rec.get("effectiveDateTime"),
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "observations.csv", index=False)
    log.info("Extracted %d observations", len(df))
    return len(df)
