from pydantic import BaseModel, Field


class FhirExtractResponse(BaseModel):
    status: str
    message: str = ""
    resources_extracted: dict[str, int] = Field(
        default_factory=dict,
        description="Count of records per FHIR resource type",
    )
