from pydantic import BaseModel, Field


class ChatbotBuildIndexRequest(BaseModel):
    rebuild: bool = Field(default=False, description="Force rebuild even if index exists")


class ChatbotAskRequest(BaseModel):
    question: str = Field(..., description="Healthcare question to ask")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of documents to retrieve")
