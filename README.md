# astrbot_plugin_vllm_embedding_adapter

A plugin that fixes AstrBot's incompatibility with vLLM as the embedding model provider.

## Background

AstrBot's built-in `openai_embedding` adapter is incompatible with vLLM for two reasons:

1. **Base64 encoding mismatch** – The OpenAI Python SDK sends `encoding_format=base64` by default. vLLM may return the embedding bytes in a format the client cannot automatically decode.
2. **URL normalization** – AstrBot's URL-normalization logic can mangle vLLM's base URL in some configurations.

This plugin registers a dedicated `vllm_embedding` provider type that talks to the vLLM REST API directly via `httpx`, explicitly requesting `encoding_format=float` to always receive plain JSON float arrays.

## Installation

Install this plugin through AstrBot's plugin manager, or clone it into AstrBot's plugins directory.

## Usage

After installing the plugin, go to AstrBot's **Provider** configuration page and add a new embedding provider with type `vllm_embedding`.

### Configuration fields

| Field | Description | Example |
|---|---|---|
| `api_base` | Root URL of the vLLM OpenAI-compatible server | `http://localhost:8000/v1` |
| `api_key` | API key (any non-empty string works for local vLLM) | `EMPTY` |
| `embedding_model` | Name of the model loaded in vLLM | `BAAI/bge-large-zh-v1.5` |
| `embedding_dimensions` | Output vector dimension (optional, `0` = unknown) | `1024` |
| `timeout` | HTTP request timeout in seconds | `60` |

### Starting vLLM with embedding support

```bash
python -m vllm.entrypoints.openai.api_server \
  --model BAAI/bge-large-zh-v1.5 \
  --task embed \
  --port 8000
```

> **Note:** Some older versions of vLLM use `--embedding` instead of `--task embed`. Refer to the [vLLM documentation](https://docs.vllm.ai) for your installed version.

## Requirements

- AstrBot ≥ latest stable release
- `httpx` (already a dependency of AstrBot)
