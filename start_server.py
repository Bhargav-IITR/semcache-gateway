"""Simple server startup without file-watcher/reload (stable single process)."""
import uvicorn
from src.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "src.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,  # No reloader = single stable process, works with Start-Job
    )
