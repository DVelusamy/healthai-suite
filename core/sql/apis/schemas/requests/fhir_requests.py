from pydantic import BaseModel, Field


class FhirExtractDemoRequest(BaseModel):
    fhir_dir: str = Field(
        default="core/data/raw/ehr/mimic_fhir_demo/fhir/fhir",
        description="Path to directory containing .ndjson.gz files",
    )
    resource_types: list[str] = Field(
        default_factory=lambda: ["Patient", "Encounter", "Condition"],
        description="FHIR resource types to extract",
    )
