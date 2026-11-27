"""FastAPI application entrypoint."""

import logging
from fastapi import FastAPI
from src.config import settings
from src.gateway.proxy import router as proxy_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Semantic AI Gateway & Cache",
    description="Embeds incoming prompts and checks for semantic similarity to return cached responses.",
    version="0.1.0",
)

# Register routes
app.include_router(proxy_router)

@app.get("/health")
def health_check():
    return {"status": "ok", "config": {
        "embedding_model": settings.embedding_model,
        "similarity_threshold": settings.similarity_threshold,
        "upstream_base_url": settings.upstream_base_url
    }}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=settings.port,
        reload=True
    )
