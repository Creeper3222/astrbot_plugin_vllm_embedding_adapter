# AstrBot vLLM Embedding Adapter

为 AstrBot 的 `OpenAI Embedding` 提供商补齐 vLLM 兼容层，解决 vLLM 在嵌入场景下对 `dimensions` 参数不兼容、自动检测维度失败，以及知识库 / Living Memory 这类依赖嵌入维度与稳定 provider 生命周期的功能不可用问题。

## 已解决的痛点

- `OpenAI Embedding` 指向 vLLM 时，embedding 请求不再向 vLLM 传入 `dimensions` 参数。
- 管理页“测试”可正常调用 embedding。
- 管理页“自动检测嵌入维度”可正常返回维度结果。
- AstrBot 知识库初始化与检索链路可正常工作。
- AstrBot 知识库在 provider reload / 重载后，不再因为持有旧 provider 实例而在稠密检索时报 `Connection error`。
- Living Memory 的记忆召回、索引维度检查与已有索引复用链路可正常工作。

## 工作机制

- 当 `OpenAI Embedding` 提供商的 `API Key` 与本插件配置的“自定义vllm对齐秘钥”一致时，插件会把该提供商视为 vLLM 兼容模式。
- 在 vLLM 兼容模式下，运行时 embedding 请求会跳过 `dimensions` 参数。
- 如果上游返回了与 `dimensions` 相关的错误，插件会自动改为不带 `dimensions` 重试，并将当前 provider 标记为 vLLM 模式。
- 插件会缓存或推断 embedding 维度，供知识库、Living Memory 和其它依赖 `get_dim()` 的调用链使用。
- 对知识库，插件会在创建 `FaissVecDB` 和执行检索前为 vLLM embedding provider 安装动态代理，确保 provider reload 后知识库始终跟随当前 provider 实例，而不是继续使用已关闭 client 的旧实例。
- 对 Living Memory，插件会在其启动阶段额外保护已有 FAISS 索引，避免在 provider 暂时无法直接给出维度时误删旧索引。

## 插件设置

本插件只有一个配置项：

- `自定义vllm对齐秘钥`

默认值为 `vllm`。如果你改成其他值，那么对应的 `OpenAI Embedding` 提供商的 `API Key` 也要填写成同样的值，插件才会将其视为 vLLM 兼容模式。

## 使用方式

1. 安装并启用本插件。
2. 在插件设置页填写或确认“自定义vllm对齐秘钥”。
3. 打开 AstrBot 的 `OpenAI Embedding` 提供商配置。
4. 将该提供商的 `API Key` 填成与你在本插件中配置的同一个对齐秘钥。
5. `API Base URL` 指向你的 vLLM OpenAI 兼容接口，例如 `http://127.0.0.1:8001/v1/`。
6. 正常填写 embedding 模型名；如果你手动填写 `embedding_dimensions`，插件会优先复用这个值。
7. 保存后重启 AstrBot，再进行“测试”、“自动检测嵌入维度”、知识库检索或 Living Memory 记忆召回。

## 依赖说明

- 本插件没有额外的第三方 Python 依赖。
- 运行依赖由 AstrBot 主程序环境提供，仓库内的 `requirements.txt` 仅用于明确“无需额外安装插件专属依赖”。

## 设计边界

- 不新增新的 provider 类型，仍然复用 AstrBot 原有的 `openai_embedding`。
- 不修改 AstrBot 本体磁盘文件，只在运行时做内存 patch。
- 不使用 `plugin_data`，只依赖 AstrBot 的插件主配置。
- 当前方案默认以重启 AstrBot 后生效作为最稳妥路径；同时知识库对 provider reload 也增加了运行时保护。
- 对无法从模型名推断维度且又没有现有索引可复用的场景，仍建议先执行一次“自动检测嵌入维度”并保存结果。

## 版本

- 当前版本：`v0.1.0`