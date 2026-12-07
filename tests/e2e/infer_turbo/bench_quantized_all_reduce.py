# SPDX-License-Identifier: Apache-2.0
"""Run on Atlas A2 with torchrun --standalone --nproc-per-node=4."""

import os
from time import perf_counter

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from infer_turbo.distributed.device_communicators.quantized_all_reduce import QuantizedAllReduce


def latency_ms(operation, sample, group):
    buffer = torch.empty_like(sample)
    for _ in range(5):
        operation(buffer.copy_(sample))
    dist.barrier(group=group)
    torch.npu.synchronize()
    start = perf_counter()
    for _ in range(30):
        operation(buffer.copy_(sample))
    torch.npu.synchronize()
    elapsed = torch.tensor([(perf_counter() - start) * 1000 / 30], device=sample.device)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=group)
    return elapsed.item()


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        group = dist.group.WORLD
        size = dist.get_world_size(group)
        assert size in (2, 4, 8)
        sample = torch.ones((8192, 5120), device="npu", dtype=torch.bfloat16)
        sample[:, 1::2] = -1
        quantizer = QuantizedAllReduce(group, min_numel=16777216)
        result = quantizer.all_reduce(sample)
        torch.testing.assert_close(result, sample * size, atol=0, rtol=0)
        assert quantizer.quantized_calls == 1
        baseline = latency_ms(lambda t: dist.all_reduce(t, group=group), sample, group)
        quantized = latency_ms(quantizer.all_reduce, sample, group)
        if dist.get_rank(group) == 0:
            print(f"TP{size} 80 MiB BF16 {baseline:.3f} ms, INT8 {quantized:.3f} ms")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
