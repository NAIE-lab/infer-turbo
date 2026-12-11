#!/bin/bash
# 125 的 4–7 卡，TP=4。传 A 使用未安装 wheel 的基线，传 B 启用三个优化。
# /work 为测试输出目录，/model、/draft 为只读权重挂载点。
# 125 上两组均以 taskset -c 0-23,48-71 启动，并在镜像中预设以下变量。
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_SERVER_DEV_MODE=1 VLLM_HOST_IP=127.0.0.1
export VLLM_NO_USAGE_STATS=1 HCCL_DETERMINISTIC=true OMP_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
set -eu
cd /work
arm=$1
exec > "$arm.server.log" 2>&1
if [[ "$arm" = B ]]; then
    export INFER_TURBO_ENABLE_GDN_REUSE=1 INFER_TURBO_ENABLE_FA3=1 INFER_TURBO_ENABLE_FA3_SKIP_CPU_SYNC=1
fi
echo $$ > "$arm.pid"
exec vllm serve /model --served-model-name qwen --host 127.0.0.1 --port 8050 --tensor-parallel-size 4 \
    --quantization ascend --dtype bfloat16 --max-model-len 21504 --max-num-seqs 8 --max-num-batched-tokens 2048 \
    --gpu-memory-utilization 0.88 --enable-prompt-tokens-details --no-enable-prefix-caching --language-model-only \
    --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":7,"enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[8,16,24,32,40,48,56,64]}' \
    --generation-config vllm
