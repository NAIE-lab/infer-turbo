# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.v1.attention.backend import AttentionType
from vllm_ascend.device.hardware import AscendDeviceType

from infer_turbo.fa3_ops import select_fa3


@pytest.mark.parametrize("change", ["supported", "c8", "pcp", "draft", "tag", "sink"])
def test_qwen_dflash_fa3_guards(monkeypatch, change):
    from vllm.compilation import backends
    from vllm_ascend.device import device_config

    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    monkeypatch.setattr(backends, "model_tag", "eagle_head" if change == "tag" else "dflash_head")
    config = NS(
        model_config=NS(hf_config=NS(architectures=["Qwen3_5ForConditionalGeneration"])),
        speculative_config=NS(method="dflash", draft_model_config=NS(
            architectures=["EagleModel" if change == "draft" else "DFlash2DraftModel"])),
        cache_config=NS(cache_dtype="auto"), quant_config=NS(enable_c8_quant=change == "c8"),
        parallel_config=NS(pipeline_parallel_size=1, prefill_context_parallel_size=2 if change == "pcp" else 1,
                           decode_context_parallel_size=1),
    )
    selector = NS(attn_type=AttentionType.DECODER, dtype=torch.bfloat16, kv_cache_dtype="auto", has_sink=change == "sink")
    assert select_fa3(config, selector) == (change == "supported")
