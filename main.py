from __future__ import annotations

from typing import Any

from astrbot.api import logger
from astrbot.api.star import Context, Star, register
from astrbot.core.config.astrbot_config import AstrBotConfig

from .patches import apply_patches, normalize_alignment_secret


PLUGIN_DESC = "为 AstrBot 的 OpenAI Embedding 提供商补齐 vLLM 兼容层，避免向 vLLM 传入 dimensions 参数。"


@register(
    "vllm_embedding_adapter",
    "Creeper3222",
    PLUGIN_DESC,
    "v0.1.0",
)
class VLLMEmbeddingAdapterPlugin(Star):
    def __init__(
        self,
        context: Context,
        config: AstrBotConfig | dict[str, Any] | None = None,
    ) -> None:
        super().__init__(context)
        self.context = context
        self.config = config or {}

    async def initialize(self) -> None:
        alignment_secret = self._resolve_alignment_secret()
        apply_patches(alignment_secret)
        logger.info(
            "[vLLM Embedding Adapter] 插件初始化完成。当前对齐秘钥已生效。"
        )

    async def terminate(self) -> None:
        logger.info(
            "[vLLM Embedding Adapter] 插件停止。补丁为进程级内存 patch，如需完全卸载请重启 AstrBot。"
        )

    def _resolve_alignment_secret(self) -> str:
        getter = getattr(self.config, "get", None)
        if callable(getter):
            raw_secret = getter("vllm_alignment_secret", "vllm")
        else:
            raw_secret = "vllm"
        return normalize_alignment_secret(raw_secret)