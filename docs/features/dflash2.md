# Qwen DFlash2 在 v0.30.0 上的增量优化

infer-turbo 0.2.4 将 vLLM Ascend [#20345](https://github.com/vllm-project/vllm-ascend/pull/20345)、[#23935](https://github.com/vllm-project/vllm-ascend/pull/23935) 和 [#21444](https://github.com/vllm-project/vllm-ascend/pull/21444) 回移到 Model Runner V2。

在每个 worker 的 Linux 推理环境中安装本插件。启用 FA3 时还需安装针对相同硬件、CANN、torch、torch-npu 和 Python 构建的 `flash-attn-npu==0.6.0`。使用源码构建时可在 [v0.6.0](https://github.com/MinghuasLab/flash-attention-npu/tree/v0.6.0) 的递归克隆中运行以下命令。

```bash
FLASH_ATTN_BUILD_NPU=910 FLASH_ATTN_BUILD_VERSION=v3 python -m pip wheel --no-deps --no-build-isolation . -w dist
python -m pip install --no-deps dist/flash_attn_npu-0.6.0*.whl ./infer_turbo-0.2.4-py3-none-any.whl
```

服务和各 worker 使用以下环境变量。三个特性均默认关闭。已有 `VLLM_PLUGINS` 名单时将 `infer_turbo` 和 Ascend 插件保留在名单中。

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export INFER_TURBO_ENABLE_GDN_REUSE=1
export INFER_TURBO_ENABLE_FA3=1
export INFER_TURBO_ENABLE_FA3_SKIP_CPU_SYNC=1
```

- GDN 复用同批次中相同 cache spec 和 builder 类型的请求布局，每组继续使用独立的物理状态索引。日志 `infer-turbo GDN metadata reuse active` 表示至少一个组已复用布局。
- Qwen 目标模型须配套 `DFlash2DraftModel` 草稿，投机方法为 `dflash`。0.30.0 V2 要求在 speculative config 中设置 `"enforce_eager": true`。目标模型可以使用 `FULL_DECODE_ONLY`。
- A2/A3 上使用 FP16/BF16 计算和 KV Cache。C8、PP/PCP/DCP 大于 1 等配置继续使用基线后端。日志 `Using Ascend FA3 attention backend` 表示层已选择 FA3。
- 跳过 CPU 序列长度同步要求目标为 `Qwen3_5ForConditionalGeneration`、目标同时使用 FA3 和 fused GDN、草稿全部使用 FA3，且未使用 KV transfer、offload 和自适应验证。以 V2 日志 `Speculative CPU length synchronization bypass enabled` 检查最终决策。
- 回退时清除对应环境变量，并重启服务及 worker。
