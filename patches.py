from __future__ import annotations

import inspect
import os
import traceback
from ipaddress import ip_address
from typing import Any
from urllib.parse import urlparse

import httpx
from openai import AsyncOpenAI
from quart import request

from astrbot.api import logger
from astrbot.core.provider.provider import EmbeddingProvider
from astrbot.core.provider.sources.openai_embedding_source import OpenAIEmbeddingProvider
from astrbot.dashboard.routes.config import ConfigRoute
from astrbot.dashboard.routes.route import Response

_DEFAULT_ALIGNMENT_SECRET = "vllm"
_alignment_secret = _DEFAULT_ALIGNMENT_SECRET
_dimension_cache: dict[str, int] = {}
_served_model_cache: dict[str, str] = {}

_COMMON_MODEL_DIMENSIONS = {
    "bge-m3": 1024,
    "bge-large-en-v1.5": 1024,
    "bge-large-zh-v1.5": 1024,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}

_RUNTIME_PATCH_MARKER = "__vllm_embedding_adapter_runtime_patch__"
_DASHBOARD_PATCH_MARKER = "__vllm_embedding_adapter_dashboard_patch__"
_KB_HELPER_PATCH_MARKER = "__vllm_embedding_adapter_kb_helper_patch__"
_KB_RETRIEVAL_PATCH_MARKER = "__vllm_embedding_adapter_kb_retrieval_patch__"
_LIVINGMEMORY_PATCH_MARKER = "__vllm_embedding_adapter_livingmemory_patch__"

_ORIGINAL_IS_VLLM_ATTR = "__vllm_embedding_adapter_original_is_vllm__"
_ORIGINAL_MARK_AS_VLLM_ATTR = "__vllm_embedding_adapter_original_mark_as_vllm__"
_ORIGINAL_EMBEDDING_KWARGS_ATTR = (
    "__vllm_embedding_adapter_original_embedding_kwargs__"
)
_ORIGINAL_GET_DIM_ATTR = "__vllm_embedding_adapter_original_get_dim__"
_ORIGINAL_GET_EMBEDDING_ATTR = "__vllm_embedding_adapter_original_get_embedding__"
_ORIGINAL_GET_EMBEDDINGS_ATTR = (
    "__vllm_embedding_adapter_original_get_embeddings__"
)
_ORIGINAL_GET_EMBEDDING_DIM_ATTR = (
    "__vllm_embedding_adapter_original_get_embedding_dim__"
)
_ORIGINAL_KB_HELPER_ENSURE_VEC_DB_ATTR = (
    "__vllm_embedding_adapter_original_kb_helper_ensure_vec_db__"
)
_ORIGINAL_KB_RETRIEVE_ATTR = "__vllm_embedding_adapter_original_kb_retrieve__"
_ORIGINAL_LIVINGMEMORY_DIM_CHECK_ATTR = (
    "__vllm_embedding_adapter_original_livingmemory_dim_check__"
)


def normalize_alignment_secret(secret: Any) -> str:
    normalized = str(secret or "").strip()
    return normalized or _DEFAULT_ALIGNMENT_SECRET


def get_alignment_secret() -> str:
    return _alignment_secret


def apply_patches(alignment_secret: Any) -> None:
    global _alignment_secret

    _alignment_secret = normalize_alignment_secret(alignment_secret)

    if not getattr(OpenAIEmbeddingProvider, _RUNTIME_PATCH_MARKER, False):
        if hasattr(OpenAIEmbeddingProvider, "_is_vllm"):
            setattr(
                OpenAIEmbeddingProvider,
                _ORIGINAL_IS_VLLM_ATTR,
                OpenAIEmbeddingProvider._is_vllm,
            )
        if hasattr(OpenAIEmbeddingProvider, "_mark_as_vllm"):
            setattr(
                OpenAIEmbeddingProvider,
                _ORIGINAL_MARK_AS_VLLM_ATTR,
                OpenAIEmbeddingProvider._mark_as_vllm,
            )
        setattr(
            OpenAIEmbeddingProvider,
            _ORIGINAL_EMBEDDING_KWARGS_ATTR,
            OpenAIEmbeddingProvider._embedding_kwargs,
        )
        setattr(
            OpenAIEmbeddingProvider,
            _ORIGINAL_GET_DIM_ATTR,
            OpenAIEmbeddingProvider.get_dim,
        )
        setattr(
            OpenAIEmbeddingProvider,
            _ORIGINAL_GET_EMBEDDING_ATTR,
            OpenAIEmbeddingProvider.get_embedding,
        )
        if hasattr(OpenAIEmbeddingProvider, "get_embeddings"):
            setattr(
                OpenAIEmbeddingProvider,
                _ORIGINAL_GET_EMBEDDINGS_ATTR,
                OpenAIEmbeddingProvider.get_embeddings,
            )
        setattr(OpenAIEmbeddingProvider, _RUNTIME_PATCH_MARKER, True)
        logger.info("[vLLM Embedding Adapter] 已记录 OpenAIEmbeddingProvider 原始实现。")

    OpenAIEmbeddingProvider._is_vllm = _patched_is_vllm
    OpenAIEmbeddingProvider._mark_as_vllm = _patched_mark_as_vllm
    OpenAIEmbeddingProvider._embedding_kwargs = _patched_embedding_kwargs
    OpenAIEmbeddingProvider.get_dim = _patched_get_dim
    OpenAIEmbeddingProvider.get_embedding = _patched_get_embedding
    OpenAIEmbeddingProvider.get_embeddings = _patched_get_embeddings

    if not getattr(ConfigRoute, _DASHBOARD_PATCH_MARKER, False):
        setattr(
            ConfigRoute,
            _ORIGINAL_GET_EMBEDDING_DIM_ATTR,
            ConfigRoute.get_embedding_dim,
        )
        setattr(ConfigRoute, _DASHBOARD_PATCH_MARKER, True)
        logger.info("[vLLM Embedding Adapter] 已记录 ConfigRoute.get_embedding_dim 原始实现。")

    ConfigRoute.get_embedding_dim = _patched_get_embedding_dim
    _patch_knowledge_base_runtime()
    _patch_livingmemory_initializer()

    logger.info("[vLLM Embedding Adapter] 补丁已应用，后续将使用插件配置的对齐秘钥判断 vLLM 兼容模式。")


def _patched_is_vllm(self: OpenAIEmbeddingProvider) -> bool:
    if _runtime_vllm_detected(self):
        return True

    api_key = str(self.provider_config.get("embedding_api_key", "") or "").strip()
    alignment_secret = get_alignment_secret()
    if alignment_secret and api_key.lower() == alignment_secret.lower():
        provider_id = self.provider_config.get("id", "unknown")
        logger.info(
            f"[vLLM Embedding Adapter] {provider_id}: API Key 与插件侧对齐秘钥匹配，启用 vLLM 兼容模式。"
        )
        return True

    provider_id = str(self.provider_config.get("id", "") or "").lower()
    api_base = _normalized_api_base(self)
    if "vllm" in provider_id or "vllm" in api_base:
        provider_id_display = self.provider_config.get("id", "unknown")
        logger.info(
            f"[vLLM Embedding Adapter] {provider_id_display}: 通过 provider id/api base 检测到 vLLM。"
        )
        return True

    return False


def _patched_mark_as_vllm(self: OpenAIEmbeddingProvider) -> None:
    setattr(self, "_is_vllm_detected", True)
    setattr(self, "_vllm_embedding_adapter_detected", True)
    logger.info("[vLLM Embedding Adapter] 运行时已将当前 embedding provider 标记为 vLLM。")


def _patched_embedding_kwargs(self: OpenAIEmbeddingProvider) -> dict:
    kwargs: dict[str, int] = {}
    provider_id = self.provider_config.get("id", "unknown")
    embedding_dim_config = self.provider_config.get("embedding_dimensions", "")

    if _patched_is_vllm(self):
        logger.info(
            f"[vLLM Embedding Adapter] {provider_id}: 当前 provider 处于 vLLM 兼容模式，跳过 dimensions 参数。"
        )
        return kwargs

    if embedding_dim_config not in (None, ""):
        try:
            kwargs["dimensions"] = int(embedding_dim_config)
            logger.info(
                f"[vLLM Embedding Adapter] {provider_id}: 保留 dimensions 参数 {kwargs['dimensions']}。"
            )
        except (ValueError, TypeError):
            logger.warning(
                f"[vLLM Embedding Adapter] {provider_id}: embedding_dimensions 不是有效整数: '{embedding_dim_config}'。"
            )

    return kwargs


def _patched_get_dim(self: OpenAIEmbeddingProvider) -> int:
    provider_id = self.provider_config.get("id", "unknown")

    configured_dim = _configured_dimension(self.provider_config)
    if configured_dim:
        return configured_dim

    cached_dim = _get_cached_dimension(self)
    if cached_dim:
        logger.info(
            f"[vLLM Embedding Adapter] {provider_id}: 使用缓存/自动检测到的嵌入维度 {cached_dim}。"
        )
        return cached_dim

    if _patched_is_vllm(self):
        inferred_dim = _infer_dimension_from_model(
            self.provider_config.get("embedding_model", "")
        )
        if inferred_dim:
            logger.info(
                f"[vLLM Embedding Adapter] {provider_id}: 根据模型名推断嵌入维度 {inferred_dim}。"
            )
            _cache_detected_dimension(self, inferred_dim)
            return inferred_dim

    original_get_dim = getattr(OpenAIEmbeddingProvider, _ORIGINAL_GET_DIM_ATTR, None)
    if callable(original_get_dim):
        dim = original_get_dim(self)
        if isinstance(dim, int) and dim > 0:
            return dim

    logger.warning(
        f"[vLLM Embedding Adapter] {provider_id}: 当前无法确定嵌入维度，仍将返回 0。"
    )
    return 0


async def _patched_get_embedding(
    self: OpenAIEmbeddingProvider, text: str
) -> list[float]:
    await _ensure_vllm_runtime_ready(self)
    request_model = await _resolve_request_model(self)
    kwargs = self._embedding_kwargs()
    try:
        embedding = await self.client.embeddings.create(
            input=text,
            model=request_model,
            **kwargs,
        )
        vector = embedding.data[0].embedding
        _cache_detected_dimension(self, len(vector))
        return vector
    except Exception as exc:
        if _should_retry_without_dimensions(exc, kwargs):
            provider_id = self.provider_config.get("id", "unknown")
            logger.warning(
                f"[vLLM Embedding Adapter] {provider_id}: 捕获到 dimensions 相关错误，改为不带 dimensions 重试。"
            )
            embedding = await self.client.embeddings.create(
                input=text,
                model=request_model,
            )
            _patched_mark_as_vllm(self)
            vector = embedding.data[0].embedding
            _cache_detected_dimension(self, len(vector))
            return vector
        raise


async def _patched_get_embeddings(
    self: OpenAIEmbeddingProvider, text: list[str]
) -> list[list[float]]:
    await _ensure_vllm_runtime_ready(self)
    request_model = await _resolve_request_model(self)
    kwargs = self._embedding_kwargs()
    try:
        embeddings = await self.client.embeddings.create(
            input=text,
            model=request_model,
            **kwargs,
        )
        vectors = [item.embedding for item in embeddings.data]
        if vectors:
            _cache_detected_dimension(self, len(vectors[0]))
        return vectors
    except Exception as exc:
        if _should_retry_without_dimensions(exc, kwargs):
            provider_id = self.provider_config.get("id", "unknown")
            logger.warning(
                f"[vLLM Embedding Adapter] {provider_id}: 批量 embedding 捕获到 dimensions 相关错误，改为不带 dimensions 重试。"
            )
            embeddings = await self.client.embeddings.create(
                input=text,
                model=request_model,
            )
            _patched_mark_as_vllm(self)
            vectors = [item.embedding for item in embeddings.data]
            if vectors:
                _cache_detected_dimension(self, len(vectors[0]))
            return vectors
        raise


async def _patched_get_embedding_dim(self: ConfigRoute):
    post_data = await request.json
    provider_config = post_data.get("provider_config", None) if post_data else None
    if not provider_config:
        return Response().error("缺少参数 provider_config").__dict__

    try:
        from astrbot.core.provider.provider import EmbeddingProvider
        from astrbot.core.provider.register import provider_cls_map

        provider_type = provider_config.get("type", None)
        if not provider_type:
            return Response().error("provider_config 缺少 type 字段").__dict__

        if provider_type not in provider_cls_map:
            try:
                self.core_lifecycle.provider_manager.dynamic_import_provider(provider_type)
            except ImportError:
                logger.error(traceback.format_exc())
                return (
                    Response()
                    .error("提供商适配器加载失败，请检查提供商类型配置或查看服务端日志")
                    .__dict__
                )

        if provider_type not in provider_cls_map:
            return Response().error(f"未找到适用于 {provider_type} 的提供商适配器").__dict__

        provider_metadata = provider_cls_map[provider_type]
        cls_type = provider_metadata.cls_type
        if not cls_type:
            return Response().error(f"无法找到 {provider_type} 的类").__dict__

        test_config = provider_config.copy()
        test_config.pop("embedding_dimensions", None)

        inst = cls_type(test_config, {})
        if not isinstance(inst, EmbeddingProvider):
            return Response().error("提供商不是 EmbeddingProvider 类型").__dict__

        init_fn = getattr(inst, "initialize", None)
        if inspect.iscoroutinefunction(init_fn):
            await init_fn()

        vec = await inst.get_embedding("echo")
        dim = len(vec)
        _cache_detected_dimension(provider_config, dim)

        logger.info(
            f"[vLLM Embedding Adapter] 检测到 {provider_config.get('id', 'unknown')} 的嵌入向量维度为 {dim}。"
        )
        return Response().ok({"embedding_dimensions": dim}).__dict__
    except Exception as exc:
        logger.error(traceback.format_exc())
        return Response().error(f"获取嵌入维度失败: {exc!s}").__dict__


def _normalized_api_base(self: OpenAIEmbeddingProvider) -> str:
    api_base = str(getattr(self, "api_base_normalized", "") or "").strip().lower()
    if api_base:
        return api_base
    return str(self.provider_config.get("embedding_api_base", "") or "").strip().lower()


def _effective_api_base(self: OpenAIEmbeddingProvider) -> str:
    api_base = (
        str(self.provider_config.get("embedding_api_base", "https://api.openai.com/v1") or "https://api.openai.com/v1")
        .strip()
        .removesuffix("/")
        .removesuffix("/embeddings")
    )
    if api_base and not api_base.endswith("/v1") and not api_base.endswith("/v4"):
        api_base = api_base + "/v1"
    return api_base


def _runtime_vllm_detected(self: OpenAIEmbeddingProvider) -> bool:
    return bool(
        getattr(self, "_is_vllm_detected", False)
        or getattr(self, "_vllm_embedding_adapter_detected", False)
    )


def _should_force_direct_transport(self: OpenAIEmbeddingProvider) -> bool:
    explicit_proxy = str(self.provider_config.get("proxy", "") or "").strip()
    if explicit_proxy:
        return False

    host = (urlparse(_effective_api_base(self)).hostname or "").strip().lower()
    if not host:
        return False

    if host in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}:
        return True

    try:
        parsed_host = ip_address(host)
    except ValueError:
        return False

    return parsed_host.is_loopback or parsed_host.is_private


async def _ensure_vllm_runtime_ready(self: OpenAIEmbeddingProvider) -> None:
    if not _patched_is_vllm(self):
        return

    if not _should_force_direct_transport(self):
        return

    if getattr(self, "_vllm_embedding_adapter_direct_client_ready", False):
        return

    timeout = int(self.provider_config.get("timeout", 20))
    provider_id = self.provider_config.get("id", "unknown")
    old_client = getattr(self, "client", None)
    new_http_client = httpx.AsyncClient(timeout=timeout, trust_env=False)
    self.client = AsyncOpenAI(
        api_key=self.provider_config.get("embedding_api_key"),
        base_url=_effective_api_base(self),
        timeout=timeout,
        http_client=new_http_client,
    )
    setattr(self, "_vllm_embedding_adapter_direct_client_ready", True)

    logger.info(
        f"[vLLM Embedding Adapter] {provider_id}: 检测到本地/内网 vLLM 端点，已切换为 trust_env=False 的直连 OpenAI client。"
    )

    if old_client is not None and old_client is not self.client:
        close_fn = getattr(old_client, "close", None)
        if callable(close_fn):
            try:
                await close_fn()
            except Exception:
                logger.debug(
                    f"[vLLM Embedding Adapter] {provider_id}: 关闭旧 OpenAI client 时出现异常，已忽略。"
                )


def _configured_dimension(provider_config: dict[str, Any]) -> int | None:
    embedding_dim_config = provider_config.get("embedding_dimensions", "")
    if embedding_dim_config in (None, ""):
        return None
    try:
        dim = int(embedding_dim_config)
    except (ValueError, TypeError):
        return None
    return dim if dim > 0 else None


def _infer_dimension_from_model(model_name: Any) -> int | None:
    normalized_model = str(model_name or "").strip().lower()
    for model_key, dim in _COMMON_MODEL_DIMENSIONS.items():
        if model_key in normalized_model:
            return dim
    return None


def _get_cached_dimension(source: Any) -> int | None:
    if hasattr(source, "_vllm_embedding_adapter_detected_dim"):
        dim = getattr(source, "_vllm_embedding_adapter_detected_dim")
        if isinstance(dim, int) and dim > 0:
            return dim

    cache_key = _provider_cache_key(source)
    if not cache_key:
        return None

    dim = _dimension_cache.get(cache_key)
    if isinstance(dim, int) and dim > 0:
        return dim
    return None


def _get_cached_served_model(source: Any) -> str | None:
    cached_model = getattr(source, "_vllm_embedding_adapter_request_model", None)
    if isinstance(cached_model, str) and cached_model.strip():
        return cached_model.strip()

    cache_key = _provider_cache_key(source)
    if not cache_key:
        return None

    cached_model = _served_model_cache.get(cache_key)
    if isinstance(cached_model, str) and cached_model.strip():
        return cached_model.strip()
    return None


def _cache_detected_dimension(source: Any, dim: int) -> None:
    if not isinstance(dim, int) or dim <= 0:
        return

    if hasattr(source, "provider_config"):
        setattr(source, "_vllm_embedding_adapter_detected_dim", dim)

    cache_key = _provider_cache_key(source)
    if cache_key:
        _dimension_cache[cache_key] = dim


def _cache_served_model(source: Any, model_name: str) -> None:
    normalized_model = str(model_name or "").strip()
    if not normalized_model:
        return

    setattr(source, "_vllm_embedding_adapter_request_model", normalized_model)

    cache_key = _provider_cache_key(source)
    if cache_key:
        _served_model_cache[cache_key] = normalized_model


async def _resolve_request_model(self: OpenAIEmbeddingProvider) -> str:
    configured_model = str(
        getattr(self, "model", "")
        or self.provider_config.get("embedding_model", "")
        or ""
    ).strip()
    if not configured_model or not _patched_is_vllm(self):
        return configured_model

    cached_model = _get_cached_served_model(self)
    if cached_model:
        return cached_model

    provider_id = self.provider_config.get("id", "unknown")
    available_models = await _list_vllm_models(self)
    resolved_model = _match_vllm_served_model(configured_model, available_models)
    if resolved_model:
        _cache_served_model(self, resolved_model)
        if resolved_model != configured_model:
            logger.info(
                f"[vLLM Embedding Adapter] {provider_id}: 已将配置模型名 {configured_model} 对齐到 vLLM served-model-name {resolved_model}。"
            )
        return resolved_model

    basename_model = configured_model.rsplit("/", 1)[-1].strip()
    if basename_model and basename_model != configured_model:
        _cache_served_model(self, basename_model)
        logger.warning(
            f"[vLLM Embedding Adapter] {provider_id}: 未能从 /models 精确匹配 {configured_model}，回退为 basename 模型名 {basename_model}。"
        )
        return basename_model

    _cache_served_model(self, configured_model)
    return configured_model


async def _list_vllm_models(self: OpenAIEmbeddingProvider) -> list[dict[str, str]]:
    provider_id = self.provider_config.get("id", "unknown")
    try:
        models = await self.client.models.list()
    except Exception as exc:
        logger.warning(
            f"[vLLM Embedding Adapter] {provider_id}: 拉取 /models 失败，暂时无法自动对齐 served-model-name: {exc!s}"
        )
        return []

    results: list[dict[str, str]] = []
    for item in getattr(models, "data", []) or []:
        item_id = str(getattr(item, "id", "") or "").strip()
        item_root = str(getattr(item, "root", "") or "").strip()
        if not item_id:
            continue
        results.append({"id": item_id, "root": item_root})
    return results


def _match_vllm_served_model(
    configured_model: str,
    available_models: list[dict[str, str]],
) -> str | None:
    normalized_configured = configured_model.strip().lower()
    basename_model = configured_model.rsplit("/", 1)[-1].strip().lower()

    for item in available_models:
        model_id = str(item.get("id", "") or "").strip()
        model_root = str(item.get("root", "") or "").strip()
        if model_id.lower() == normalized_configured:
            return model_id
        if model_root and model_root.lower() == normalized_configured:
            return model_id
        if basename_model and model_id.lower() == basename_model:
            return model_id
    return None


def _provider_cache_key(source: Any) -> str:
    if hasattr(source, "provider_config"):
        provider_config = getattr(source, "provider_config", {}) or {}
    elif isinstance(source, dict):
        provider_config = source
    else:
        provider_config = {}

    provider_id = str(provider_config.get("id", "") or "").strip().lower()
    if provider_id:
        return f"id:{provider_id}"

    api_base = str(provider_config.get("embedding_api_base", "") or "").strip().lower()
    model = str(provider_config.get("embedding_model", "") or "").strip().lower()
    api_key = str(provider_config.get("embedding_api_key", "") or "")
    cache_key = "|".join(part for part in (api_base, model, api_key) if part)
    return cache_key


class _DynamicEmbeddingProviderProxy(EmbeddingProvider):
    def __init__(
        self,
        kb_helper: Any,
        provider_id: str,
        fallback_provider: EmbeddingProvider,
    ) -> None:
        provider_config = dict(getattr(fallback_provider, "provider_config", {}) or {})
        provider_settings = dict(
            getattr(fallback_provider, "provider_settings", {}) or {}
        )
        super().__init__(provider_config, provider_settings)
        self._kb_helper = kb_helper
        self._provider_id = provider_id
        self._fallback_provider = fallback_provider

    def bind(
        self,
        kb_helper: Any,
        provider_id: str,
        fallback_provider: EmbeddingProvider,
    ) -> None:
        if isinstance(fallback_provider, _DynamicEmbeddingProviderProxy):
            fallback_provider = getattr(
                fallback_provider,
                "_fallback_provider",
                fallback_provider,
            )
        self._kb_helper = kb_helper
        self._provider_id = provider_id
        self._fallback_provider = fallback_provider
        self._sync_state_from_provider(fallback_provider)

    def _sync_state_from_provider(self, provider: EmbeddingProvider) -> None:
        provider_config = getattr(provider, "provider_config", None)
        if isinstance(provider_config, dict):
            self.provider_config = provider_config
        provider_settings = getattr(provider, "provider_settings", None)
        if isinstance(provider_settings, dict):
            self.provider_settings = provider_settings

    def _resolve_provider(self) -> EmbeddingProvider:
        provider = _resolve_current_embedding_provider(
            getattr(self, "_kb_helper", None),
            getattr(self, "_provider_id", ""),
            getattr(self, "_fallback_provider", None),
        )
        if provider is self:
            provider = getattr(self, "_fallback_provider", None)
        if not isinstance(provider, EmbeddingProvider):
            raise ValueError(
                f"无法为知识库 provider {getattr(self, '_provider_id', 'unknown')} 获取当前可用的 Embedding Provider"
            )
        self._fallback_provider = provider
        self._sync_state_from_provider(provider)
        return provider

    async def get_embedding(self, text: str) -> list[float]:
        provider = self._resolve_provider()
        return await provider.get_embedding(text)

    async def get_embeddings(self, text: list[str]) -> list[list[float]]:
        provider = self._resolve_provider()
        return await provider.get_embeddings(text)

    def get_dim(self) -> int:
        provider = self._resolve_provider()
        return provider.get_dim()

    def get_model(self) -> str:
        provider = self._resolve_provider()
        return provider.get_model()

    def set_model(self, model_name: str) -> None:
        provider = self._resolve_provider()
        provider.set_model(model_name)

    def meta(self):
        provider = self._resolve_provider()
        return provider.meta()


def _resolve_current_embedding_provider(
    kb_helper: Any,
    provider_id: str,
    fallback_provider: Any,
) -> Any:
    if isinstance(fallback_provider, _DynamicEmbeddingProviderProxy):
        fallback_provider = getattr(
            fallback_provider,
            "_fallback_provider",
            fallback_provider,
        )

    provider = fallback_provider
    provider_manager = getattr(kb_helper, "prov_mgr", None)
    inst_map = getattr(provider_manager, "inst_map", None)
    if isinstance(inst_map, dict) and provider_id:
        current_provider = inst_map.get(provider_id)
        if current_provider is not None and not isinstance(
            current_provider,
            _DynamicEmbeddingProviderProxy,
        ):
            provider = current_provider
    return provider


def _provider_uses_vllm_alignment(provider: Any) -> bool:
    if not isinstance(provider, EmbeddingProvider):
        return False

    if _runtime_vllm_detected(provider):
        return True

    provider_config = getattr(provider, "provider_config", {}) or {}
    api_key = str(provider_config.get("embedding_api_key", "") or "").strip()
    alignment_secret = get_alignment_secret()
    if alignment_secret and api_key.lower() == alignment_secret.lower():
        return True

    provider_id = str(provider_config.get("id", "") or "").strip().lower()
    api_base = str(provider_config.get("embedding_api_base", "") or "").strip().lower()
    return "vllm" in provider_id or "vllm" in api_base


def _install_kb_dynamic_provider_proxy(kb_helper: Any, vec_db: Any | None = None) -> None:
    if kb_helper is None:
        return

    kb = getattr(kb_helper, "kb", None)
    provider_id = str(getattr(kb, "embedding_provider_id", "") or "").strip()
    if not provider_id:
        return

    vec_db = vec_db or getattr(kb_helper, "vec_db", None)
    if vec_db is None:
        return

    current_provider = getattr(vec_db, "embedding_provider", None)
    fallback_provider = _resolve_current_embedding_provider(
        kb_helper,
        provider_id,
        getattr(current_provider, "_fallback_provider", current_provider),
    )
    if not _provider_uses_vllm_alignment(fallback_provider):
        return

    if isinstance(current_provider, _DynamicEmbeddingProviderProxy):
        current_provider.bind(kb_helper, provider_id, fallback_provider)
        return

    vec_db.embedding_provider = _DynamicEmbeddingProviderProxy(
        kb_helper,
        provider_id,
        fallback_provider,
    )
    logger.info(
        "[vLLM Embedding Adapter] 已为知识库 %s 安装动态 embedding provider 代理，后续将按 provider_id 刷新当前实例。",
        getattr(kb, "kb_id", provider_id),
    )


def _patch_knowledge_base_runtime() -> None:
    try:
        from astrbot.core.knowledge_base.kb_helper import KBHelper
        from astrbot.core.knowledge_base.retrieval.manager import RetrievalManager
    except Exception:
        return

    if not getattr(KBHelper, _KB_HELPER_PATCH_MARKER, False):
        setattr(
            KBHelper,
            _ORIGINAL_KB_HELPER_ENSURE_VEC_DB_ATTR,
            KBHelper._ensure_vec_db,
        )
        setattr(KBHelper, _KB_HELPER_PATCH_MARKER, True)
        logger.info(
            "[vLLM Embedding Adapter] 已记录 KnowledgeBase KBHelper._ensure_vec_db 原始实现。"
        )

    KBHelper._ensure_vec_db = _patched_kb_helper_ensure_vec_db

    if not getattr(RetrievalManager, _KB_RETRIEVAL_PATCH_MARKER, False):
        setattr(
            RetrievalManager,
            _ORIGINAL_KB_RETRIEVE_ATTR,
            RetrievalManager.retrieve,
        )
        setattr(RetrievalManager, _KB_RETRIEVAL_PATCH_MARKER, True)
        logger.info(
            "[vLLM Embedding Adapter] 已记录 KnowledgeBase RetrievalManager.retrieve 原始实现。"
        )

    RetrievalManager.retrieve = _patched_kb_retrieve


async def _patched_kb_helper_ensure_vec_db(self: Any) -> Any:
    original_method = getattr(type(self), _ORIGINAL_KB_HELPER_ENSURE_VEC_DB_ATTR, None)
    if not callable(original_method):
        raise RuntimeError("KBHelper._ensure_vec_db 原始实现不存在，无法应用 vLLM 适配补丁。")

    vec_db = await original_method(self)
    _install_kb_dynamic_provider_proxy(self, vec_db)
    return vec_db


async def _patched_kb_retrieve(
    self: Any,
    query: str,
    kb_ids: list[str],
    kb_id_helper_map: dict[str, Any],
    top_k_fusion: int = 20,
    top_m_final: int = 5,
) -> Any:
    for kb_id in kb_ids:
        kb_helper = kb_id_helper_map.get(kb_id)
        if kb_helper is not None:
            _install_kb_dynamic_provider_proxy(kb_helper)

    original_method = getattr(type(self), _ORIGINAL_KB_RETRIEVE_ATTR, None)
    if not callable(original_method):
        raise RuntimeError(
            "RetrievalManager.retrieve 原始实现不存在，无法应用 vLLM 适配补丁。"
        )

    return await original_method(
        self,
        query=query,
        kb_ids=kb_ids,
        kb_id_helper_map=kb_id_helper_map,
        top_k_fusion=top_k_fusion,
        top_m_final=top_m_final,
    )


def _patch_livingmemory_initializer() -> None:
    try:
        from data.plugins.astrbot_plugin_livingmemory.core.plugin_initializer import (
            PluginInitializer,
        )
    except Exception:
        return

    if not getattr(PluginInitializer, _LIVINGMEMORY_PATCH_MARKER, False):
        setattr(
            PluginInitializer,
            _ORIGINAL_LIVINGMEMORY_DIM_CHECK_ATTR,
            PluginInitializer._check_and_fix_dimension_mismatch,
        )
        setattr(PluginInitializer, _LIVINGMEMORY_PATCH_MARKER, True)
        logger.info(
            "[vLLM Embedding Adapter] 已记录 LivingMemory PluginInitializer 的索引维度检查原始实现。"
        )

    PluginInitializer._check_and_fix_dimension_mismatch = (
        _patched_livingmemory_check_and_fix_dimension_mismatch
    )


async def _patched_livingmemory_check_and_fix_dimension_mismatch(
    self: Any, index_path: str
) -> None:
    original_method = getattr(
        type(self),
        _ORIGINAL_LIVINGMEMORY_DIM_CHECK_ATTR,
        None,
    )

    if not os.path.exists(index_path):
        return None

    provider = getattr(self, "embedding_provider", None)
    current_dim = 0
    if provider is not None:
        try:
            current_dim = int(provider.get_dim() or 0)
        except Exception:
            current_dim = 0

    if current_dim > 0:
        if callable(original_method):
            return await original_method(self, index_path)
        return None

    try:
        import faiss

        old_index = faiss.read_index(index_path)
        old_dim = int(getattr(old_index, "d", 0) or 0)
    except Exception:
        if callable(original_method):
            return await original_method(self, index_path)
        return None

    if old_dim > 0 and provider is not None:
        _cache_detected_dimension(provider, old_dim)
        logger.warning(
            "[vLLM Embedding Adapter] LivingMemory 当前无法从 provider 直接确定维度，"
            f"已复用现有索引维度 {old_dim} 并保留索引文件: {index_path}"
        )
        return None

    if callable(original_method):
        return await original_method(self, index_path)
    return None


def _should_retry_without_dimensions(exc: Exception, kwargs: dict[str, Any]) -> bool:
    if "dimensions" not in kwargs:
        return False
    error_msg = str(exc).lower()
    return "dimensions" in error_msg or "matryoshka" in error_msg