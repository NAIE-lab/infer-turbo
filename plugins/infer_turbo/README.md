# infer_turbo 团队开发与安装指南

`infer_turbo` 是面向 `vllm==0.30.0` 和 `vllm-ascend==0.30.0` 的增量插件。团队成员向 `NAIE-lab/infer-turbo` 的 `0.30.0release` 分支提交优化。CI 将已合入的优化一起打成一个 wheel，用户可以直接安装目标版本，无需逐个安装历史补丁。

## 下载与安装

| 已安装的 vLLM / vLLM Ascend | 插件版本 | wheel 文件与获取方式 |
| --- | --- | --- |
| 两者均为 0.30.0 | **0.2.1 · PR #19000** | [0.2.1 发布页及 wheel](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.1)，也可按下文从本分支构建。 |

使用有权访问团队仓库的 GitHub 账号，在 Releases 下载对应版本的 wheel。验证 PR 时，从对应 Actions 运行下载构建产物。激活运行 vLLM 的 Python 环境，然后在 wheel 所在目录执行：

```bash
pip install infer_turbo-0.2.1-py3-none-any.whl
```

**还需启用通信量化。** 将 `{"quantized_all_reduce_config":{"enable":true}}` 合入服务已有的 `--additional-config`，重启服务和全部 worker。不设置时默认关闭。发布后的下载页提供 SHA-256 和 CI 记录，多节点安装与回滚见第 5 节。[查看已发布版本](https://github.com/NAIE-lab/infer-turbo/releases)

本分支以 vLLM Ascend 的 `releases/v0.30.0` 提交 [8ffce5a](https://github.com/vllm-project/vllm-ascend/commit/8ffce5a1715102102d91ceb56129e93d3307dcf2) 为基线。CPU 测试验证安装后的插件入口、量化数值和回退路径，NPU 多卡验证使用下文的基准脚本。后续适配其他基线时，从对应的上游提交新建 `<版本>release` 分支，移植适用的增量改动，同时更新并验证插件的依赖版本。

## 1. 从团队分支拉个人特性分支

有仓库读取权限的成员可以[创建个人私有 fork](https://github.com/NAIE-lab/infer-turbo/fork)。若已创建过，直接复用个人 fork。以下命令使用 Bash，示例特性分支名为 `feat/quant-allreduce`。将 `YOUR_GITHUB_LOGIN` 换成自己的账号。[团队分支](https://github.com/NAIE-lab/infer-turbo/tree/0.30.0release)

```bash
# 首次配置：origin 指向个人仓库，team 指向团队仓库
git clone https://github.com/YOUR_GITHUB_LOGIN/infer-turbo.git
cd infer-turbo
git remote add team https://github.com/NAIE-lab/infer-turbo.git

# 每个新特性都从团队最新提交开始
git fetch team
git switch --no-track -c feat/quant-allreduce team/0.30.0release
```

个人 fork 只需创建一次。开发下一项优化时，重复最后两条命令，并换一个能描述该特性的分支名。

## 2. 以 AllReduce 量化为例新增优化

**用相对路径定位上游源码。** 团队增量代码统一放在 `plugins/infer_turbo/src/`。适配上游文件时，把路径前缀 `vllm_ascend/` 换成这个目录，保留其余目录与文件名。例如，上游通信器和 Turbo 子类都位于 `distributed/device_communicators/npu_communicator.py`。Turbo 通过继承和插件注册接入，用户安装的官方 Python 文件保持原样。

| 上游接入位置 | 对应的 Turbo 文件 | 职责 |
| --- | --- | --- |
| [平台选择通信器](../../vllm_ascend/platform.py) | [platform.py](src/platform.py) | 适配 `NPUPlatform.get_device_communicator_cls()`，返回 Turbo 子类路径。 |
| [NPU 通信器](../../vllm_ascend/distributed/device_communicators/npu_communicator.py) | [distributed/device_communicators/npu_communicator.py](src/distributed/device_communicators/npu_communicator.py) | `TurboNPUCommunicator` 继承上游类，在 `all_reduce()` 选择量化或原有路径。 |
| 配置工厂 | [ascend_config.py](src/ascend_config.py) | 注册具备 PR 配置字段的子类，复用正式版配置校验，处理 TP 上限、FlashComm1/SP 互斥和旧版显式开关。 |
| PR #19000 数值实现 | [quantized_all_reduce.py](src/distributed/device_communicators/quantized_all_reduce.py) | 各 rank 共享逐通道 FP32 最大绝对值，按 `127 // world_size` 设定编码范围，使用 NPU 量化、INT8 SUM 和 NPU 反量化，返回独立 BF16 结果。 |

开发下一项优化时，先定位目标调用点，再在对应相对路径添加适配代码。新增辅助函数就近放在所属模块。若两个优化共用同一个通信器入口，应在已有适配器中明确两者的选择顺序。
平台发现阶段的 `infer_turbo.plugin:register_platform_config` 会先注册配置字段，供独立启动的 EngineCore 和 worker 在解析配置时使用。该入口返回 None，设备平台继续由官方 Ascend 插件提供。
插件自身的注册入口保留在 [plugin.py](src/plugin.py)，由 [pyproject.toml](pyproject.toml) 声明为 `infer_turbo.plugin:register`。打包时，setuptools 将 `src/` 映射为 Python 包 `infer_turbo`，其子目录沿用同一导入前缀；根目录的 `vllm_ascend/` 供开发时对照。提交特性时在 [tests/ut/infer_turbo](../../tests/ut/infer_turbo/test_quant_allreduce.py) 添加覆盖该路径的测试。

0.2.1 集成 [PR #19000](https://github.com/vllm-project/vllm-ascend/pull/19000) 在官方 0.30.0 上的回移。**安装后默认关闭，启动服务时显式开启**：

```bash
vllm serve /path/to/model --tensor-parallel-size 4 \
  --additional-config '{"quantized_all_reduce_config":{"enable":true,"min_numel":16777216}}'
```

已有 `--additional-config` 时把字段合入同一个 JSON。每个 worker 都必须安装相同 wheel 并重启。量化适用于 Atlas A2、2～8 个 rank 的通信组、至少二维且最后一维 ≥64 的 BF16 张量，默认门限为单次通信 32 MiB。TP4、图模式和 MTP 均不被强制关闭；小载荷继续使用原精度。FlashComm1/SP 替换 TP AllReduce 时会关闭此优化，融合通信可能绕过该入口。CPU 侧不读取 NPU 张量标量。日志 `Quantized AllReduce enabled` 表示配置已生效，各通信器首次实际执行量化后记录 `infer_turbo PR19000 INT8 AllReduce executed`。worker 计数器是 Python 调用次数，图重放不会重复计数。

### 提交前在本地复现 wheel 验证

从仓库根目录开始，使用独立的 Python 3.12 环境执行以下命令。临时目录可避免测试意外导入工作区代码。CI 也使用 PyTorch 2.10.0 CPU 和模拟的 NPU 算子，此步骤无需 NPU。

```bash
REPO=$(pwd)
TEST_DIR=$(mktemp -d)
python -m pip install build
python -m build --wheel --outdir "$TEST_DIR/dist" plugins/infer_turbo
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps --force-reinstall "$TEST_DIR"/dist/*.whl
(cd "$TEST_DIR" && python "$REPO/tests/ut/infer_turbo/test_quant_allreduce.py")
```

测试通过时输出 `OK`。其中目录检查会确认 wheel 包含与上游同路径的通信器，且没有打入 `vllm_ascend/` 文件。`--no-deps` 用于这次 CPU 打包测试，跳过 vLLM、Ascend 运行时依赖。覆盖范围包括插件入口函数的发现和导入；真实引擎启动、HCCL 通信和模型性能属于另一项验证。仓库另附[可选的多卡基准脚本](../../tests/e2e/infer_turbo/bench_quantized_all_reduce.py)。

## 3. 将特性 PR 合回团队分支

在仓库根目录提交实际改动。示例将插件源码和单元测试一并提交；若改了基准脚本或工作流，也将对应文件加入提交。

```bash
git add plugins/infer_turbo tests/ut/infer_turbo
git diff --cached --stat
git commit -s -m "feat(infer_turbo): integrate PR 19000 quantized AllReduce"
git push -u origin feat/quant-allreduce
```

1. 在 GitHub 创建 PR，选择 **base repository** 为 `NAIE-lab/infer-turbo`，**base** 为 `0.30.0release`，**head repository** 为个人 fork，**compare** 为 `feat/quant-allreduce`。提交前确认页面上的变更文件只有本次特性涉及的内容。
2. 在 PR 中写明调用入口、生效条件、回退行为和测试结果。若同一入口已有其他优化先合入，将最新的 `team/0.30.0release` 合并到个人特性分支，解决冲突后重新测试并推送。
3. 查看 PR 的 **Checks → infer_turbo wheel → build-and-test**。该任务构建 wheel、安装 wheel、在源码目录外运行 CPU 测试并上传产物。评审通过后，将 PR 合入团队的 `0.30.0release` 分支。[工作流配置](../../.github/workflows/infer_turbo_wheel.yml)

## 4. 下载合入后 CI 构建的 wheel

**给使用者。** 在本文开头按基线选择对应的 Release，从 Assets 下载 wheel，并用发布说明中的 SHA-256 核验文件。

**给开发者。** 要验证 PR 或某次合入的特定提交，打开 [infer_turbo wheel 工作流](https://github.com/NAIE-lab/infer-turbo/actions/workflows/infer_turbo_wheel.yml)，选择对应分支和提交 SHA 的成功运行，在摘要的 **下载本次构建** 中点击带完整文件名的链接。这里下载的是 ZIP，解压得到 wheel。产物名包含插件版本和目标 vLLM Ascend 版本；同版本的不同提交以运行记录区分。

**给维护者。** 发布新版本时，在同一个 PR 中更新 `pyproject.toml` 的 `version` 和本指南的推荐下载信息（版本、文件名、标签链接）。团队分支的 `push` 通过 CPU 测试后，工作流将本次测试的 wheel 原样上传到 `v<基线版本>-infer-turbo-v<插件版本>` 的 GitHub Release。已发布版本保留首次发布的文件，后续同版本构建可从 Actions 获取。PR 构建仅提供 Actions 产物。

## 5. 在已有 vLLM Ascend 0.30.0 的环境中安装

将下载的 wheel 复制到每个 worker 的 Python 环境。在 wheel 所在目录，用启动 vLLM 的同一个解释器安装。以下命令以 0.2.1 为例，其他版本请替换文件名。

```bash
python -m pip show vllm vllm-ascend
# 确认两者均为 0.30.0 后安装本地 wheel
pip install infer_turbo-0.2.1-py3-none-any.whl
python -m pip check
python -m pip show infer_turbo
```

若验证环境已有相同版本号、此次下载的是另一个提交的 wheel，可先执行 `python -m pip uninstall -y infer_turbo`，再执行上述安装命令，确保当前安装对应所选 CI 运行。

安装完成后重启引擎和所有 worker。vLLM 默认发现插件；如果部署显式设置了 `VLLM_PLUGINS`，将 `infer_turbo` 追加到已有名单，并让所有 worker 使用相同配置。可用下面的命令检查包名、版本和注册入口：

```bash
python -c "from importlib.metadata import distribution; d = distribution('infer_turbo'); print(d.version, [(e.name, e.value) for e in d.entry_points if e.group == 'vllm.general_plugins'])"
```

0.2.1 应显示 `infer_turbo.plugin:register`。需要关闭单项优化时，在已有 `--additional-config` 中合入 `{"quantized_all_reduce_config":{"enable":false}}` 并重启。需要回滚整个插件时，在每个 worker 执行 `python -m pip uninstall -y infer_turbo` 并重启。
