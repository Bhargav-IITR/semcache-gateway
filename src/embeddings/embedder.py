"""Local embedding model wrapper using sentence-transformers."""

import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from src.config import settings

logger = logging.getLogger(__name__)


class PromptEmbedder:
    """Wrapper around SentenceTransformer for generating normalized prompt embeddings."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.embedding_model
        logger.info(f"Loading embedding model: {self.model_name}...")
        self.model = SentenceTransformer(self.model_name)
        logger.info("Embedding model loaded successfully.")

    def embed(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for the given text."""
        cleaned_text = self._normalize_text(text)
        # Encode and convert to float32 numpy array
        vector = self.model.encode(cleaned_text, normalize_embeddings=True)
        return vector.astype(np.float32).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embeddings for a batch of texts."""
        cleaned_texts = [self._normalize_text(t) for t in texts]
        vectors = self.model.encode(cleaned_texts, normalize_embeddings=True)
        return [v.astype(np.float32).tolist() for v in vectors]

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalize prompt text by stripping whitespace and lowercasing."""
        if not text:
            return ""
        return " ".join(text.strip().lower().split())


# Global embedder singleton
embedder = PromptEmbedder()
