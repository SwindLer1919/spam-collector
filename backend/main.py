from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.classifier import SpamClassifier
from backend.config import Settings, get_settings
from backend.db import MessageStore
from backend.routers.api import router
from backend.schemas import Health

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("spam-collector")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.store = MessageStore(settings.db_path)
        app.state.classifier = SpamClassifier(
            settings.model_path, settings.metadata_path, settings.spam_threshold
        )
        try:
            app.state.classifier.load()
        except FileNotFoundError as exc:
            logger.warning("%s (/classify 503 döndürecek)", exc)
        except Exception:
            logger.exception(
                "Model dosyası okunamadı, `python -m ml.train` ile yeniden eğitin "
                "(/classify 503 döndürecek)"
            )
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description=(
            "Spam mesajları sınıflandırır, toplar ve kullanıcı geri bildirimiyle "
            "modeli yeniden eğitir."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.get("/health", response_model=Health, tags=["Sistem"])
    def health():
        loaded = app.state.classifier.is_loaded
        return {
            "status": "ok" if loaded else "degraded",
            "model_loaded": loaded,
            "version": settings.version,
        }

    return app


app = create_app()
