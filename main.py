from fastapi import FastAPI

from core.commons.config import SQLITE_URL
from core.commons.logger import get_logger
from core.sql.apis.routes.imaging_router import router as imaging_router
from core.sql.apis.routes.text_router import router as text_router
from core.sql.apis.routes.ehr_router import router as ehr_router
from core.sql.apis.routes.fhir_router import router as fhir_router
from core.sql.apis.routes.feedback_router import router as feedback_router
from core.sql.apis.routes.chatbot_router import router as chatbot_router
from core.sql.apis.routes.translator_router import router as translator_router
from core.sql.database.database_manager import init_db
from core.sql.database.db_defaults import seed_defaults

log = get_logger(__name__)

app = FastAPI(title="HealthAI Suite", version="0.1.0")

# ── routers ────────────────────────────────────────────────────────────
app.include_router(imaging_router)
app.include_router(text_router)
app.include_router(ehr_router)
app.include_router(fhir_router)
app.include_router(feedback_router)
app.include_router(chatbot_router)
app.include_router(translator_router)


@app.on_event("startup")
def on_startup() -> None:
    log.info("Initialising database …  (%s)", SQLITE_URL)
    init_db()
    seed_defaults()
    log.info("HealthAI Suite is ready.")


@app.get("/health", tags=["Health"])
def health_check() -> dict:
    return {"status": "ok", "service": "healthai-suite"}
