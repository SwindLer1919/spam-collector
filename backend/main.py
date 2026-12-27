from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.classifier import SpamClassifier
from backend.config import ROOT, Settings, get_settings
from backend.db import MessageStore
from backend.routers.api import router
from backend.schemas import Health
from backend.sync import SyncManager, build_sources
from backend.telegram_bot import TelegramBot

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("spam-collector")
FRONTEND = ROOT / "frontend" / "dist"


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
        sync = app.state.sync = SyncManager(
            app.state.store,
            app.state.classifier,
            build_sources(settings),
            settings.sync_interval,
            settings.notify,
            settings.max_text_length,
        )
        sync.start()
        bot = None
        if token := settings.telegram_token.get_secret_value():
            bot = TelegramBot(
                token, settings.telegram_allowed_chats, app.state.store, app.state.classifier
            )
            bot.start()
        yield
        sync.stop()
        if bot:
            bot.stop()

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
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)

    @app.middleware("http")
    async def block_foreign_origins(request: Request, call_next):
        # Giriş ekranı yok: ziyaret edilen başka bir site, tarayıcı üzerinden
        # mesaj ekleyip silemesin ya da eğitim başlatamasın.
        origin = request.headers.get("origin")
        if (
            origin
            and request.method not in ("GET", "HEAD", "OPTIONS")
            and origin not in settings.cors_origins
            and urlsplit(origin).netloc != request.headers.get("host")
        ):
            return JSONResponse({"detail": "Bu adresten istek kabul edilmiyor"}, 403)
        return await call_next(request)

    app.include_router(router)

    @app.get("/health", response_model=Health, tags=["Sistem"])
    def health():
        loaded = app.state.classifier.is_loaded
        return {
            "status": "ok" if loaded else "degraded",
            "model_loaded": loaded,
            "version": settings.version,
        }

    # arayüz derlenmişse ayrı bir sunucuya gerek kalmadan buradan açılır
    if FRONTEND.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
    return app


app = create_app()
