# 混批调度与分段归约

长提示与短解码请求同批执行时，新请求的入批时机影响首字等待，整批归约还可能让少量解码行随长提示一起进入 INT8 路径。两项优化可分别启用，均默认关闭。仅开启 [infer-ops GDN](infer-ops.md) 会保留原有调度与归约策略。

## 使用方式

按 [main 安装说明](../../README.md#从源码安装)安装插件并确保 vLLM 加载 `infer_turbo`。以下示例使用 vLLM / vLLM Ascend 0.30.0，在所有 rank 上设置相同的环境变量。先将 `MODEL` 设为本地模型目录。

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export INFER_TURBO_ENABLE_MEGA_GDN=0
export INFER_TURBO_ENABLE_INFER_OPS_GDN=1
export INFER_TURBO_SPLIT_MIXED_AR=1

vllm serve "$MODEL" --tensor-parallel-size 4 \
    --async-scheduling --scheduler-cls infer_turbo.prefill_policy.PrefillScheduler \
    --max-num-seqs 8 --max-num-batched-tokens 21504 \
    --additional-config '{"quantized_all_reduce_config":{"enable":true,"min_numel":16777216},"lm_head_quantization":"w8a8_dynamic"}'
```

示例中 GDN 需要匹配的 `infer_ops` 包，动态量化 LM Head 是验证时的独立配置。已有 `--additional-config` 时合并配置。要恢复原调度，移除 `--scheduler-cls`。要恢复整批归约，设置 `INFER_TURBO_SPLIT_MIXED_AR=0` 并重启服务及 worker。

## 生效条件

- `PrefillScheduler` 适用于 DP1、PP1、先到先服务的异步调度。队首请求的输出上限至少 2048、提示至少 2048 token 且不超过单步预算时，如果多个请求等待入批且没有正在分块的预填充，每步最多新增一个请求。KV 分配、前缀缓存和抢占仍由原调度器处理。
- 对输出上限较短的请求，如果长提示等待入批或有预填充分块正在运行，可为刚开始的解码留出一步。当队首提示长度超过单步预算减 2048 时，最多留两步。对照用的 `infer_turbo.latency.BalancedScheduler` 和 `infer_turbo.latency.LatencyScheduler` 分别最多留两步和四步。
- 分段依赖 [INT8 AllReduce](quantized-allreduce.md)、V2 和四个通信 rank。输入需为连续二维 BF16 张量，列数至少 64，元素数达到量化阈值。仅在 CPU 侧累积行数严格递增、覆盖全部输入且末段长度至少是其余各段最大长度的两倍时，才在末段前拆分。两侧各自应用量化阈值，较小的一侧可以保留 BF16。
- 若末段长度超过 `budget - min(2048, budget // 8)`，且之前每个请求都不超过 `1 + num_speculative_tokens` 行，沿用整批归约，避免多一次通信和拼接。此处 `budget` 为 `max_num_batched_tokens`。缺少可用的分段信息时也沿用整批归约。
- 启用分段后，首次实际命中会记录 `infer_turbo mixed TP split executed`。按 rank 观察通信器实例的 `mixed_splits`、`full_step_bypasses` 和 `quantized_calls`，比较请求前后的计数差，排除预热影响。

## 移植前的实机对照

使用 Qwen3.6-27B-W8A8、Ascend 910B4、TP4、BF16 SSM、MTP 5、`FULL_DECODE_ONLY`、`HCCL_OP_EXPANSION_MODE=AIV`，单步预算 21504。两组均使用 `infer_ops 0.1.0+gdn.1`，未安装桥接扩展。对照组使用 `0.2.6+gdn.2` 和 BalancedScheduler，实验组使用 `0.2.6+gdn.4`、PrefillScheduler 和分段归约。数据来自移植前的实验包，不能直接推算当前 main 或正式包的性能。

| 场景 | 输出吞吐对照 → 实验 (tok/s) | 平均 TTFT 对照 → 实验 (ms) | 平均 TPOT 变化 |
| --- | ---: | ---: | ---: |
| S1 · 8192 入 / 8192 出，8 并发 | 981.11 → 992.99 | 1584.49 → 1404.08 | +0.70% |
| S2 · 20480 入 / 300 出，4 并发 | 108.19 → 108.39 | 2929.64 → 2781.20 | +1.39% |
| S3 · GSM8K，8 并发 | 608.59 → 590.82 | 354.28 → 338.91 | +2.10% |
| S4 · LongBench，8 并发，四轮合计 | 86.12 → 85.79 | 5269.02 → 5055.34 | +5.31% |
| S5 · 20480 入 / 300 出，单并发 | 69.76 → 69.75 | 2106.82 → 2110.91 | -0.18% |

S3 两组均答对 59/64。S4 重复使用同一组 24 题，原始均分从 65.28 升到 67.22，代码补全题 17 有三次从 84 分降到 13 分。S4 平均首字等待缩短，同时平均 TPOT 上升，四轮中三轮的 P95 TPOT 上升。上线前应在实际负载上同时复核精度和尾延迟。
