import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from modelwatch.api.routes import router
from modelwatch.config import get_settings
from modelwatch.db.session import init_db
from modelwatch.logging_config import configure_logging
from modelwatch.ml.registry import ArtifactsNotFoundError

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, settings.environment)

    app = FastAPI(title=settings.app_name)
    app.include_router(router)

    @app.on_event("startup")
    def on_startup() -> None:
        init_db()
        logger.info(f"{settings.app_name} starting in {settings.environment} mode")

    @app.exception_handler(ArtifactsNotFoundError)
    def handle_missing_artifacts(request: Request, exc: ArtifactsNotFoundError) -> JSONResponse:
        logger.error(f"Missing model artifacts: {exc}")
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(f"Unhandled error on {request.method} {request.url.path}")
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    return app


app = create_app()
