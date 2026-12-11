# SPDX-License-Identifier: Apache-2.0
"""Qwen DFlash2 FA3 selection and V2 device-length policy from #21444."""
from functools import wraps
from importlib.metadata import version
from importlib.util import find_spec
import os

QWEN_TARGETS = {
    "Qwen3NextForCausalLM", "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM",
    "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration",
}
FA3_MODULE = "infer_turbo.attention.flash_attention_v3"
FA3_BACKEND = FA3_MODULE + ".AscendFlashAttentionBackend"


def _qwen_dflash(config):
    if config is None or config.model_config is None:
        return False
    spec = config.speculative_config
    return (
        not QWEN_TARGETS.isdisjoint(config.model_config.hf_config.architectures or ())
        and spec is not None and spec.method == "dflash" and spec.draft_model_config is not None
        and "DFlash2DraftModel" in (spec.draft_model_config.architectures or ())
    )


def select_fa3(config, selector):
    import torch
    from vllm.compilation import backends
    from vllm.v1.attention.backend import AttentionType
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    if not _qwen_dflash(config) or backends.model_tag not in ("backbone", "dflash_head"):
        return False
    parallel = config.parallel_config
    return (
        get_ascend_device_type() in (AscendDeviceType.A2, AscendDeviceType.A3)
        and selector.attn_type == AttentionType.DECODER
        and selector.dtype in (torch.float16, torch.bfloat16)
        and selector.kv_cache_dtype in (None, "auto", "float16", "bfloat16")
        and config.cache_config.cache_dtype in ("auto", "float16", "bfloat16")
        and not getattr(config.quant_config, "enable_c8_quant", False)
        and not getattr(config.speculative_config, "enable_adaptive_verification", False)
        and parallel.pipeline_parallel_size == parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1
        and not any(getattr(selector, key, False) for key in (
            "use_mla", "use_sparse", "use_compress", "use_pcp", "use_dcp", "has_sink",
            "use_mm_prefix", "use_per_head_quant_scales", "use_batch_invariant", "use_adaptive_verification", "use_rswa",
        ))
    )


def can_use_device_lengths(runner):
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
    from vllm_ascend.ops.gdn_attn_builder import AscendGDNFusedAttentionBackend

    config = runner.vllm_config
    if not (
        _qwen_dflash(config)
        and runner.model_config.architecture == "Qwen3_5ForConditionalGeneration"
        and isinstance(runner.model_state, MambaHybridModelState)
        and config.kv_transfer_config is None and not runner.sync_spec_pp_cpu_counts
        and runner.adaptive_verification is None and not runner.ascend_config.sparse_kv_offload_config.enabled
        and runner.ascend_config.kvpp_config.size == 1
    ):
        return False
    draft = {g.backend for groups in getattr(runner.speculator, "attn_groups", ()) for g in groups}
    target = {g.backend for groups in runner.attn_groups for g in groups}
    if not draft or not target:
        return False
    from infer_turbo.attention.flash_attention_v3 import AscendFlashAttentionBackend as FA3

    return draft == {FA3} and target == {FA3, AscendGDNFusedAttentionBackend}


def register_fa3():
    from vllm.config import get_current_vllm_config_or_none
    from vllm.compilation import backends
    from vllm.logger import logger
    from vllm_ascend.platform import NPUPlatform
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    original = NPUPlatform.get_attn_backend_cls.__func__
    if getattr(original, "_infer_turbo_fa3", False):
        return
    if find_spec("flash_attn_npu_3") is None or version("flash-attn-npu").split("+")[0] != "0.6.0":
        raise RuntimeError("INFER_TURBO_ENABLE_FA3 requires flash-attn-npu==0.6.0")

    @wraps(original)
    def select(cls, selected_backend, attn_selector_config, num_heads=None):
        baseline = original(cls, selected_backend, attn_selector_config, num_heads)
        if baseline == "vllm_ascend.attention.attention_v1.AscendAttentionBackend" and select_fa3(
            get_current_vllm_config_or_none(), attn_selector_config
        ):
            logger.info_once("infer-turbo selected FA3 0.6.0 for %s", backends.model_tag)
            return FA3_BACKEND
        return baseline

    select._infer_turbo_fa3 = True
    NPUPlatform.get_attn_backend_cls = classmethod(select)
    if os.environ.get("INFER_TURBO_ENABLE_FA3_SKIP_CPU_SYNC") == "1":
        original_sync = NPUModelRunner._can_skip_spec_cpu_length_sync

        @wraps(original_sync)
        def can_skip(self):
            return original_sync(self) or can_use_device_lengths(self)

        NPUModelRunner._can_skip_spec_cpu_length_sync = can_skip
