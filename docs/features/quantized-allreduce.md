# INT8 AllReduce 通信量化

此特性适用于 vLLM / vLLM Ascend 0.30.0 和 Atlas A2，随 infer-turbo 0.2.0 起提供。建议使用 0.2.5 或更新版本。0.2.5 修复了 `GroupCoordinatorPatch` 直接创建原生通信器时绕过量化的问题。先完成插件安装，再按下文启用。 [下载与安装指南](../../README.md#使用指南)

使用 V2 和 TP4 时，可另设 `INFER_TURBO_SPLIT_MIXED_AR=1`，按长短段分别应用量化阈值。默认沿用整批归约。参见[混批调度与分段归约](mixed-prefill.md)。

## 启用条件与配置

通信量化将符合条件的 BF16 张量量化为 INT8 后执行 AllReduce，再返回 BF16 结果。对 Atlas A2 上的四卡服务，可用以下命令启动。将 `/path/to/model` 换成模型路径。已有 `--additional-config` 时，只把 `quantized_all_reduce_config` 字段合入原 JSON，保留其他设置。

```bash
vllm serve /path/to/model --tensor-parallel-size 4 \
  --additional-config '{"quantized_all_reduce_config":{"enable":true,"min_numel":16777216}}'
```

| 配置或条件 | 对服务的影响 |
| --- | --- |
| `enable` | 默认 `false`。改为 `true` 后重启服务和全部 worker。部署若设置了 `VLLM_PLUGINS`，请在各进程已有名单中追加 `infer_turbo`。 |
| `min_numel` | 按**单次 AllReduce 的元素数**判断。默认 16,777,216 个 BF16 元素，即 32 MiB。小于门限的调用使用原精度。 |
| 设备与并行度 | 量化路径支持 Atlas A2、2～8 个 rank 的通信组。其他设备上显式启用可能导致启动报错。启用量化时 TP 最大为 8，更大的非 TP 通信组使用原精度。 |
| 张量与通信路径 | 输入须为 BF16、至少二维，且最后一维至少 64。FlashComm1/SP 替代 TP AllReduce 时，插件会关闭此项优化。融合通信也可能绕过该入口。 |

## 验证与回滚

先在 worker 日志中查找 `Quantized AllReduce enabled`，确认通信器已启用量化。再发送有代表性的推理请求，查找 `infer_turbo PR19000 INT8 AllReduce executed`。这是通信器首次实际执行量化的记录，可能出现在启动预热阶段。可对比请求前后各 TP rank 的 `quantized_ar.quantized_calls` 增量来确认目标负载是否命中。若只有第一条日志，优先检查单次通信是否达到门限、输入是否为 BF16，以及请求是否经过该通信器。

用同一模型、并行配置和请求集分别在开关关闭和开启时测试，比较输出质量、吞吐和延迟。要关闭量化，将已有配置中的 `enable` 改为 `false` 并重启。要卸载插件，在每个运行环境中执行 `python -m pip uninstall infer-turbo`，从显式插件名单中移除 `infer_turbo`，移除启动参数中的通信量化配置，然后重启。

## 开发与测试

以通信量化为例，按调用顺序可以找到以下接入点。[上游 PR #19000](https://github.com/vllm-project/vllm-ascend/pull/19000)

| 接入点 | 实现位置 |
| --- | --- |
| 插件发现与配置 | 平台插件入口提前注册配置，使独立启动的 EngineCore 能解析量化字段。通用插件入口注册通信器。[plugin.py](../../src/plugin.py) · [ascend_config.py](../../src/ascend_config.py) |
| 平台与通信器选择 | 平台返回 Turbo 通信器子类，`bind_patch_communicator` 同步更新已导入的 Ascend 模块中对原生通信器的引用。子类读取配置并在 `all_reduce()` 中选择执行路径。[platform.py](../../src/platform.py) · [npu_communicator.py](../../src/distributed/device_communicators/npu_communicator.py) |
| 通信算子 | 对满足门限的张量计算各 rank 共享的逐通道缩放因子，执行 INT8 求和，再反量化。新增优化若共用此入口，需定义选择顺序并测试回退行为。[quantized_all_reduce.py](../../src/distributed/device_communicators/quantized_all_reduce.py) |

从仓库根目录运行以下命令。在装有对应 vLLM Ascend 基线的 Atlas A2 环境中安装同一 wheel 后，可分别验证独立进程的配置加载，以及四卡 HCCL 通信的数值和耗时。第二条命令比较同一组 80 MiB BF16 输入的原精度与量化 AllReduce 延迟。

```bash
python tests/e2e/infer_turbo/test_spawn_config.py
torchrun --standalone --nproc-per-node=4 tests/e2e/infer_turbo/bench_quantized_all_reduce.py
```

## 性能验证

### 2026-12-07 四卡 INT8 AllReduce 专项测试

125 环境使用 4 × Ascend 910B4，运行 Qwen3.6-27B W8A8，开启 TP4、MTP5、前缀缓存和 `FULL_DECODE_ONLY` 图模式。基线 A 使用官方 vLLM Ascend 0.30.0 镜像。随后在同一容器安装 infer-turbo 0.2.0 测试 wheel，显式启用通信量化，得到 B 组。每组每场景两轮，合计 768 个正式请求。

表中时延单位为毫秒。TTFT 按请求数加权，TPOT 按有效请求数加权，均使用两轮未取整的均值。收益按 `(A − B) / A × 100%` 计算，**正值表示时延下降**。调用次数为每个 rank 两轮正式请求期间的 INT8 计数增量之和，排除预热。四个 rank 的计数相同。计数器记录 Python 调用，不重复计入已捕获图的重放。

| 场景与负载 | 并发 / 每轮请求 | A TTFT | B TTFT | TTFT 收益 | A TPOT | B TPOT | TPOT 收益 | INT8 次数 / rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 · 8K → 8K | 8 / 64 | 2,532.97 | 2,366.53 | +6.57% | 11.04 | 10.99 | +0.42% | 16,848 |
| S2 · 20K → 300 | 4 / 32 | 4,340.53 | 3,906.39 | +10.00% | 35.36 | 33.90 | +4.15% | 8,928 |
| S3 · GSM8K | 8 / 64 | 557.67 | 578.09 | -3.66% | 15.68 | 15.79 | -0.74% | 0 |
| S4 · LongBench | 8 / 24 | 5,871.03 | 5,457.44 | +7.04% | 226.50 | 233.76 | -3.20% | 3,888 |
| S5 · 20K → 300 | 1 / 8 | 2,683.10 | 2,493.66 | +7.06% | 9.47 | 8.94 | +5.58% | 2,304 |

- S1、S2、S4、S5 均命中 INT8，平均 TTFT 降低 6.57%～10.00%。S4 的平均 TPOT 增加 3.20%。
- S3 两轮均未命中 INT8，平均 TTFT 增加 3.66%。A 先于 B 运行，每组仅两轮，难以区分调度波动和未命中时的额外开销。
- S3 和 S4 允许自然结束，输出长度会影响时延。HTML 报告包含输出 token 一致性统计和四卡 HCCL 数值回归，未评估模型任务准确率。

[HTML 报告（下载后打开）](quantized-allreduce/quantized-allreduce-125.html) · [20 轮统计 CSV](quantized-allreduce/quantized-allreduce-125-rounds.csv) · [五项特性验证汇总](../../tests/performance.md)
