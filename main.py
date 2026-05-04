"""
main.py

AstrBot plugin: vLLM Embedding Adapter

Registers a `vllm_embedding` provider adapter that lets AstrBot use a
vLLM-served embedding model.  The built-in `openai_embedding` adapter is
incompatible with vLLM because the OpenAI Python SDK sends
`encoding_format=base64` by default, and the AstrBot URL-normalization
logic can also mangle vLLM's base URL.  This adapter works around both
issues by calling the vLLM REST API directly with `httpx` and by
explicitly requesting `encoding_format=float`.
"""

import httpx

from astrbot.api.star import Context, Star, register
from astrbot.core.provider.entities import ProviderType
from astrbot.core.provider.provider import EmbeddingProvider
from astrbot.core.provider.register import register_provider_adapter
from astrbot import logger


@register_provider_adapter(
    "vllm_embedding",
    "vLLM Embedding 提供商适配器",
    provider_type=ProviderType.EMBEDDING,
    default_config_tmpl={
        "type": "vllm_embedding",
        "id": "vllm_embedding",
        "enable": False,
        "api_base": "http://localhost:8000/v1",
        "api_key": "EMPTY",
        "embedding_model": "",
        "embedding_dimensions": 0,
        "timeout": 60,
    },
)
class VLLMEmbeddingProvider(EmbeddingProvider):
    """Embedding provider that talks directly to a vLLM OpenAI-compatible
    server using *httpx*, avoiding the OpenAI Python client's automatic
    base64 encoding that causes vLLM to return an incompatible response."""

    def __init__(self, provider_config: dict, provider_settings: dict) -> None:
        super().__init__(provider_config, provider_settings)

        api_base = (
            provider_config.get("api_base", "http://localhost:8000/v1")
            .strip()
            .rstrip("/")
        )
        # Ensure the URL contains the /v1 path segment that vLLM expects.
        if not api_base.endswith("/v1"):
            api_base = api_base + "/v1"

        self.api_base = api_base
        self.api_key = provider_config.get("api_key", "EMPTY") or "EMPTY"
        self.model = provider_config.get("embedding_model", "").strip()
        self.timeout = int(provider_config.get("timeout", 60))

        dim_raw = provider_config.get("embedding_dimensions", 0)
        try:
            self._dim = int(dim_raw)
        except (ValueError, TypeError):
            logger.warning(
                "[vLLM Embedding] embedding_dimensions '%s' is not a valid integer, "
                "defaulting to 0.",
                dim_raw,
            )
            self._dim = 0

        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

        provider_id = provider_config.get("id", "vllm_embedding")
        logger.info(
            "[vLLM Embedding] %s initialised – api_base=%s model=%s",
            provider_id,
            self.api_base,
            self.model,
        )

    # ------------------------------------------------------------------
    # EmbeddingProvider interface
    # ------------------------------------------------------------------

    async def get_embedding(self, text: str) -> list[float]:
        """Return the embedding vector for a single text string."""
        results = await self.get_embeddings([text])
        return results[0]

    async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a batch of text strings.

        ``encoding_format`` is explicitly set to ``"float"`` so that vLLM
        returns plain JSON arrays rather than base64-encoded binary blobs.
        """
        payload: dict = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        }

        response = await self._client.post(
            f"{self.api_base}/embeddings",
            json=payload,
        )
        response.raise_for_status()

        data = response.json()
        # vLLM (and OpenAI) return {"data": [{"embedding": [...], ...}, ...]}
        return [item["embedding"] for item in data["data"]]

    def get_dim(self) -> int:
        """Return the configured embedding dimension (0 = unknown)."""
        return self._dim

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def terminate(self) -> None:
        """Close the underlying HTTP client when the provider is torn down."""
        await self._client.aclose()


# ---------------------------------------------------------------------------
# Plugin entry point
# ---------------------------------------------------------------------------


@register(
    "astrbot_plugin_vllm_embedding_adapter",
    "Creeper3222",
    "A plugin that fixes AstrBot's incompatibility with vLLM as the embedding provider",
    "v1.0.0",
)
class VLLMEmbeddingAdapterPlugin(Star):
    """Minimal Star subclass – the real work is done by
    ``VLLMEmbeddingProvider`` which is registered at import time via the
    ``@register_provider_adapter`` decorator above."""

    def __init__(self, context: Context) -> None:
        super().__init__(context)
