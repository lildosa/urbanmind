"""Top-level API v1 router."""

from fastapi import APIRouter

from backend.app.api.v1.routes.analyses import router as analyses_router
from backend.app.api.v1.routes.health import router as health_router
from backend.app.api.v1.routes.models import router as models_router
from backend.app.api.v1.routes.uploads import router as uploads_router

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health_router)
api_v1_router.include_router(uploads_router)
api_v1_router.include_router(models_router)
api_v1_router.include_router(analyses_router)
