from core.commons.logger import get_logger
from core.sql.apis.schemas.requests.chatbot_requests import (
    ChatbotBuildIndexRequest,
    ChatbotAskRequest,
)
from core.sql.apis.schemas.responses.chatbot_responses import (
    ChatbotBuildIndexResponse,
    ChatbotAskResponse,
)

log = get_logger(__name__)


def build_index(req: ChatbotBuildIndexRequest) -> ChatbotBuildIndexResponse:
    from core.sql.utils.chatbot_service import build_index as _build, INDEX_PATH

    if INDEX_PATH.exists() and not req.rebuild:
        return ChatbotBuildIndexResponse(
            status="success",
            message="Index already exists. Set rebuild=true to force rebuild.",
        )

    result = _build()
    if result["status"] != "success":
        return ChatbotBuildIndexResponse(status="error", message=result.get("message", ""))

    log.info("Chatbot index built: %d docs", result["total_documents"])
    return ChatbotBuildIndexResponse(
        status="success",
        message=f"Index built with {result['total_documents']} documents",
        total_documents=result["total_documents"],
        embedding_dim=result["embedding_dim"],
        doc_types=result["doc_types"],
    )


def ask(req: ChatbotAskRequest) -> ChatbotAskResponse:
    from core.sql.utils.chatbot_service import query_chatbot

    try:
        result = query_chatbot(req.question, top_k=req.top_k)
    except FileNotFoundError as e:
        return ChatbotAskResponse(
            status="error",
            question=req.question,
            answer=str(e),
        )

    log.info("Chatbot query: '%s' -> %d chars answer", req.question, len(result["answer"]))
    return ChatbotAskResponse(
        status="success",
        question=result["question"],
        answer=result["answer"],
        sources=result["sources"],
    )
