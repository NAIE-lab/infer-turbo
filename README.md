# infer-turbo

**infer-turbo 是面向 vLLM / vLLM Ascend 的性能优化插件。** 团队在本仓库维护相对上游基线的增量代码，并将同一基线已合入的优化打成一个 wheel。部署时按推理环境选择插件版本，再按工作负载选择需要的特性。

## 下载列表

用有仓库读取权限的 GitHub 账号下载。先核对环境中的 vLLM 和 vLLM Ascend 版本，再选择对应行的 wheel。同一基线可直接安装目标版本。

| 插件版本 | vLLM / vLLM Ascend | 版本说明 | 下载 | 性能数据 |
| --- | --- | --- | --- | --- |
| **0.2.3** | 0.30.0 / 0.30.0 | 推荐安装。新增目标模型 LM Head 在线量化，包含 INT8 AllReduce 通信量化。 | [下载 wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.3/infer_turbo-0.2.3-py3-none-any.whl) · [发布说明与 SHA-256](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.3) | — |
| 0.2.2 | 0.30.0 / 0.30.0 | 由独立的增量插件仓库构建，包含 INT8 AllReduce 通信量化。 | [下载 wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.2/infer_turbo-0.2.2-py3-none-any.whl) · [发布说明与 SHA-256](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.2) | [查看 S1–S9 性能报告](https://github.com/NAIE-lab/infer-turbo/blob/releases/v0.30.0/tests/performance.md) |
| 0.2.1 | 0.30.0 / 0.30.0 | 修复独立启动的 EngineCore 读取特性配置的问题。 | [下载 wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.1/infer_turbo-0.2.1-py3-none-any.whl) · [发布说明与 SHA-256](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.1) | — |
| 0.2.0 | 0.30.0 / 0.30.0 | 早期版本，供已有部署复现或回滚。 | [下载 wheel](https://github.com/NAIE-lab/infer-turbo/releases/download/v0.30.0-infer-turbo-v0.2.0/infer_turbo-0.2.0-py3-none-any.whl) · [发布说明与 SHA-256](https://github.com/NAIE-lab/infer-turbo/releases/tag/v0.30.0-infer-turbo-v0.2.0) | — |

## 使用指南

```mermaid
flowchart TD
    A["确认推理环境的基线版本"] --> B["下载匹配的 wheel，校验并安装到各节点"]
    B --> C["选择特性，按特性指南配置服务"]
    C --> D["重启服务和 worker，运行代表性请求"]
    D --> E["确认特性实际生效，对照输出质量和性能"]
    E -->|满足目标| F["保留配置"]
    E -->|需要回退| G["关闭该特性或恢复先前的插件版本"]
```

### 1. 安装与核对

在服务和各 worker 使用的 Python 环境中检查基线版本。从上表下载匹配的 wheel，对照发布说明中的 SHA-256，然后在每个节点安装同一份文件。以下是 Linux 上安装 0.2.3 的示例。

```bash
python -m pip show vllm vllm-ascend
sha256sum infer_turbo-0.2.3-py3-none-any.whl
python -m pip install ./infer_turbo-0.2.3-py3-none-any.whl
python -m pip check
python -m pip show infer-turbo
```

### 2. 选择并配置特性

在特性指南中核对设备、适用场景、默认行为和启用方式。沿用已有的模型和服务启动命令，将所选特性的配置合入其中。如果部署使用 `VLLM_PLUGINS` 指定加载名单，请在服务和 worker 的已有名单中追加 `infer_turbo`。完成配置后重启相关进程。

两项特性默认关闭，可按需启用。下表中的 JSON 配置均合入服务已有的 `--additional-config`。

| 0.2.3 包含的特性 | 适用场景 | 启用方式 |
| --- | --- | --- |
| INT8 AllReduce 通信量化 | Atlas A2 上的 2～8 个 rank 将符合条件的 BF16 张量转为 INT8 做 AllReduce，再返回 BF16。单次通信的默认门限为 32 MiB。 | `{"quantized_all_reduce_config":{"enable":true}}`。[配置与验证](docs/features/quantized-allreduce.md) |
| 目标模型 LM Head 在线量化 | Model Runner V2 加载模型时，在线量化与输入词嵌入权重独立的 FP16/BF16 输出头。Atlas A2/A3 使用动态 INT8，A5 使用 MXFP8。 | 设置 `VLLM_USE_V2_MODEL_RUNNER=1`，并配置 `{"lm_head_quantization":"w8a8_dynamic"}`。[兼容范围与验证](docs/features/lm-head-quantization.md) |
| Qwen DFlash2 | 0.30.0 Model Runner V2，A2/A3 | [启用 GDN 复用和 FA3 0.6.0](docs/features/dflash2.md) · [125 实测](tests/performance.md) |

### 3. 验证效果与回滚

1. 用 `python -m pip show infer-turbo` 确认每个运行环境安装了预期版本。发送能覆盖目标场景的请求，按特性指南列出的运行信号确认优化路径确实执行。
2. 用同一模型、硬件、并行配置和请求集对照优化前后的结果。根据业务目标比较输出质量、吞吐和延迟，保留对照时的版本与配置，以便复现。
3. 若只需回退一项优化，按该特性指南恢复配置并重启。若需回退整个插件，在所有节点安装先前兼容的 wheel，恢复对应服务配置并重启。完整卸载时执行 `python -m pip uninstall infer-turbo`，从启动配置和显式插件名单中移除相应条目。

## 开发指南

```mermaid
flowchart TD
    A["Fork 团队仓库，从 main 创建特性分支"] --> B["实现增量特性，补充测试和使用说明"]
    B --> C["构建并安装 wheel，运行 CPU 与目标设备测试"]
    C --> D["向团队 main 提交 PR 并合入"]
    D --> E{"该特性需要交付到哪个基线？"}
    E -->|暂不发布| F["保留在 main，可下载 Actions 测试包"]
    E -->|例如 0.30.0| G["挑选 main 提交，向 releases/v0.30.0 提回移 PR"]
    G --> H["在目标基线验证并合入"]
    H --> I["新插件版本通过 CI 后发布 Release wheel"]
```

### 1. 从 main 开发增量特性

先创建或复用个人私有 fork。`origin` 指向个人 fork，`team` 指向团队仓库。把 `YOUR_GITHUB_LOGIN` 和示例分支名换成自己的值。[创建 fork](https://github.com/NAIE-lab/infer-turbo/fork)

```bash
git clone https://github.com/YOUR_GITHUB_LOGIN/infer-turbo.git
cd infer-turbo
git remote add team https://github.com/NAIE-lab/infer-turbo.git
git fetch team
git switch --no-track -c feat/my-optimization team/main
```

当前基线是上游 `releases/v0.30.0` 的 `8ffce5a`。先定位基线中的调用点，再把新增逻辑或适配器放在 `src/` 下。对应上游模块时沿用相对路径，例如 `vllm_ascend/platform.py` 对应 `src/platform.py`。setuptools 将 `src/` 映射为 wheel 内的 `infer_turbo` 包。[上游基线提交](https://github.com/vllm-project/vllm-ascend/commit/8ffce5a1715102102d91ceb56129e93d3307dcf2) · [打包配置](pyproject.toml)

### 2. 实现并验证特性

将特性的配置、触发条件和执行逻辑放在所属模块。需要注册新能力时，复用现有的插件入口。多个优化共用同一调用点时，在实现和测试中明确选择顺序与回退行为。在 `docs/features/` 补充面向使用者的说明，写清支持的版本、启用方法、如何确认生效以及如何关闭，并在首页的特性列表中添加入口。[插件入口](src/plugin.py)

从仓库根目录用独立的 Python 3.12 环境构建 wheel。下面的 Bash 命令从源码目录外测试安装产物，自动发现当前单元测试目录中的 `test_*.py`。`--no-deps` 用于本次 CPU 验证。

```bash
REPO=$(pwd)
TEST_DIR=$(mktemp -d)
python -m pip install build pydantic
python -m build --wheel --outdir "$TEST_DIR/dist" .
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps --force-reinstall "$TEST_DIR"/dist/*.whl
(cd "$TEST_DIR" && python -m unittest discover -s "$REPO/tests/ut/infer_turbo" -p 'test_*.py')
```

在目标设备的推理环境安装同一 wheel，覆盖启用、关闭和不满足触发条件的场景。用可复现的工作负载验证正确性和性能，并让 CI 执行新增的 CPU 回归测试。通信量化的独立进程测试和多卡基准可作为一个实例。[通信量化开发与测试](docs/features/quantized-allreduce.md#开发与测试)

### 3. 先合入 main，按需回移

将特性提交并推到个人 fork。PR 的目标选 `NAIE-lab/infer-turbo:main`，说明适用基线、启用方式、回退条件，并附上测试结果。性能改动同时记录硬件、负载和开关前后的对照数据。私有 fork 的 PR 若未触发 Actions，可在 PR 中附上本地 wheel 测试结果供评审。[团队 main 分支](https://github.com/NAIE-lab/infer-turbo/tree/main)

```bash
git add src tests docs/features README.md
git diff --cached --stat
git commit -s -m "Add incremental inference optimization"
git push -u origin feat/my-optimization
```

特性合入 `main` 后，如需交付到 0.30.0，从团队的 `releases/v0.30.0` 新建回移分支。以下示例适用于已 squash 为单个提交的特性，将 `MAIN_COMMIT_SHA` 换成其在 `main` 上的提交号。

```bash
git fetch team
git switch --no-track -c backport/my-optimization-v0.30.0 team/releases/v0.30.0
git cherry-pick -x MAIN_COMMIT_SHA
git push -u origin backport/my-optimization-v0.30.0
```

向 `releases/v0.30.0` 提交回移 PR，关联原 PR，在目标基线上验证后合入。适配新的上游基线时，发布分支与上游同名，并同步更新依赖版本、基线提交和下载列表。

### 4. 获取测试包与发布正式版本

- 验证某次提交时，在 Actions 中按分支和提交号选择成功运行，从摘要下载 ZIP 并解压。例如 `infer-turbo-0.2.2-py3-none-any.zip` 内含可用 pip 安装的 `infer_turbo-0.2.2-py3-none-any.whl`。[wheel 构建记录](https://github.com/NAIE-lab/infer-turbo/actions/workflows/infer_turbo_wheel.yml)
- 发布新版本时，在发布改动中更新 `pyproject.toml` 的插件版本和本页下载列表。发布分支收到推送后，CI 核对分支名与 wheel 声明的 vLLM Ascend 基线，测试通过后以 `v<基线版本>-infer-turbo-v<插件版本>` 创建 Release。已有同名 Release 时，该次构建的 wheel 可从 Actions 获取。[发布工作流](.github/workflows/infer_turbo_wheel.yml) · [所有正式版本](https://github.com/NAIE-lab/infer-turbo/releases)
