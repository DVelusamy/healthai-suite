from pydantic import BaseModel, Field


class ChatbotBuildIndexResponse(BaseModel):
    status: str
    message: str = ""
    total_documents: int = 0
    embedding_dim: int = 0
    doc_types: dict[str, int] = Field(default_factory=dict)


class ChatbotAskResponse(BaseModel):
    status: str
    question: str = ""
    answer: str = ""
    sources: list[dict] = Field(default_factory=list)
