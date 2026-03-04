from fastapi import APIRouter

from core.sql.apis.schemas.requests.chatbot_requests import (
    ChatbotBuildIndexRequest,
    ChatbotAskRequest,
)
from core.sql.apis.schemas.responses.chatbot_responses import (
    ChatbotBuildIndexResponse,
    ChatbotAskResponse,
)
from core.sql.controllers import chatbot_controller

router = APIRouter(prefix="/chatbot", tags=["Chatbot"])


@router.post("/build-index", response_model=ChatbotBuildIndexResponse)
def build_index(req: ChatbotBuildIndexRequest):
    return chatbot_controller.build_index(req)


@router.post("/ask", response_model=ChatbotAskResponse)
def ask(req: ChatbotAskRequest):
    return chatbot_controller.ask(req)
