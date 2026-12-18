# SPDX-License-Identifier: Apache-2.0
"""GDN on the stock Ascend metadata builder, without installing an xllm_ops alias."""

import torch
from infer_turbo.ops.mega_gdn import _prefill_buffers, prefill_plan, project_gdn, run_paged_gdn

from .runtime import bf16, dynamic, hook


def supported(layer, cfg):
    tp = layer.tp_size
    nk, nv = layer.num_k_heads // tp, layer.num_v_heads // tp
    pc = cfg.parallel_config
    conv, state = layer.get_state_dtype()
    return (
        nk in (1, 2, 4, 8, 16)
        and not layer.num_k_heads % tp
        and not layer.num_v_heads % tp
        and not nv % nk
        and 1 <= nv // nk <= 4
        and layer.head_k_dim == layer.head_v_dim == 128
        and layer.conv_kernel_size == 4
        and layer.conv1d.bias is None
        and layer.activation in ("silu", "swish")
        and layer.norm.activation == "silu"
        and layer.norm.norm_before_gate
        and layer.norm.eps == 1e-6
        and pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
        and cfg.kv_transfer_config is None
        and getattr(cfg, "lora_config", None) is None
        and not getattr(cfg, "weight_transfer_config", None)
        and 0 <= layer.num_spec <= 16
        and conv == torch.bfloat16
        and state in (torch.bfloat16, torch.float16, torch.float32)
    )


def valid_bank(conv, ssm, device, width, nv, q):
    return (
        conv.device == ssm.device == device
        and conv.dtype == torch.bfloat16
        and ssm.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and conv.ndim == 3
        and 0 < conv.size(0) < 2**31
        and conv.size(1) >= q + 2
        and conv.size(2) == width
        and conv.stride()[1:] == (width, 1)
        and ssm.shape == (conv.size(0), nv, 128, 128)
        and ssm.stride()[1:] == (16384, 128, 1)
        and conv.stride(0) >= conv.size(1) * width
        and ssm.stride(0) >= nv * 16384
        and conv.stride(0) * conv.element_size() % 32 == 0
        and ssm.stride(0) * ssm.element_size() % 32 == 0
    )


def mark_spec_prefix(meta, masks):
    """Avoid gathering/scattering the entire prefill when verification rows lead."""
    if meta.num_spec_decodes and (meta.num_prefills or meta.num_decodes):
        count = meta.num_spec_decodes
        leading = (
            isinstance(masks, torch.Tensor)
            and masks.device.type == "cpu"
            and masks.ndim == 1
            and masks.numel() >= count
            and masks[:count].all().item()
        )
        meta._mega_gdn_spec_prefix = meta.num_spec_decode_tokens if leading else None


def partitions(meta, device):
    """Check every partition before any state update, including mixed batches."""

    def indices(t):
        return isinstance(t, torch.Tensor) and t.device == device and t.dtype == torch.int32

    spec = getattr(meta, "spec_decode_metadata", None)
    if bool(meta.num_spec_decodes) != (spec is not None):
        return False
    if spec is not None:
        c = getattr(spec, "spec_causal_conv1d", None)
        p = getattr(c, "cache_indices", None)
        if meta.num_prefills or meta.num_decodes:
            for key in ("spec_token_indx", "non_spec_token_indx"):
                idx = getattr(meta, key, None)
                if not (
                    isinstance(idx, torch.Tensor)
                    and idx.device == device
                    and idx.ndim == 1
                    and idx.dtype in (torch.int32, torch.int64)
                ):
                    return False
        if not (
            indices(p)
            and p.ndim == 2
            and 1 <= p.size(1) <= 17
            and p.size(0)
            and indices(c.query_start_loc)
            and c.query_start_loc.shape == (p.size(0) + 1,)
            and indices(c.num_accepted_tokens)
            and c.num_accepted_tokens.shape == (p.size(0),)
        ):
            return False
    if meta.num_decodes:
        part = getattr(meta, "non_spec_decode_metadata", None)
        c = getattr(part, "causal_conv1d", None)
        if not (
            c
            and indices(c.cache_indices)
            and indices(c.query_start_loc)
            and c.cache_indices.ndim in (1, 2)
            and c.cache_indices.numel()
            and c.query_start_loc.ndim == 1
            and c.cache_indices.size(0) >= c.query_start_loc.numel() - 1 >= meta.num_decodes
        ):
            return False
    if meta.num_prefills:
        chunk = getattr(getattr(meta, "non_spec_prefill_metadata", None), "chunk", None)
        if not (
            getattr(chunk, "cu_seqlens_host", None) is not None
            and indices(meta.prefill_query_start_loc)
            and indices(meta.prefill_state_indices)
            and meta.prefill_state_indices.ndim == 1
            and isinstance(meta.prefill_has_initial_state, torch.Tensor)
            and meta.prefill_has_initial_state.device == device
            and meta.prefill_has_initial_state.dtype == torch.bool
            and len(chunk.cu_seqlens_host) == meta.prefill_state_indices.numel() + 1
            and meta.prefill_state_indices.shape == meta.prefill_has_initial_state.shape
            and meta.prefill_query_start_loc.numel() == meta.prefill_state_indices.numel() + 1
        ):
            return False
    return True


def _batch_plan(meta, device):
    """The Ascend builder creates a new metadata object for each scheduler step."""
    cached = getattr(meta, "_turbo_gdn_batch", None)
    if cached is not None and cached[0] == device:
        return cached
    valid = partitions(meta, device)
    q = meta.spec_decode_metadata.spec_causal_conv1d.cache_indices.size(1) if valid and meta.num_spec_decodes else 1
    plan = prefill_plan(meta) if valid and meta.num_prefills else None
    batch = device, valid, q, plan
    # Do not cache user-supplied metadata outside the hooked builder's lifetime.
    if hasattr(meta, "_turbo_gdn_batch"):
        meta._turbo_gdn_batch = batch
    return batch


def _fp32(layer, name):
    """Reuse converted constants only while PyTorch can track in-place updates."""
    tensor = getattr(layer, name)
    if tensor.dtype == torch.float32:
        return tensor
    if tensor.is_inference() or torch.is_grad_enabled():
        return tensor.float()
    key = "_turbo_fp32_" + name
    entry = getattr(layer, key, None)
    version = tensor._version
    if entry is None or entry[0] is not tensor or entry[1] != version or entry[2].device != tensor.device:
        entry = tensor, version, tensor.float()
        setattr(layer, key, entry)
    return entry[2]


def _small_prefill(inputs, rows):
    # recordStream retains the backing storage of a view. A short slice of a
    # large projection must still be copied into the stream-owned work buffers.
    return rows <= 256 and all(
        t.dtype == torch.bfloat16 and t.untyped_storage().nbytes() <= 2 * 1024 * 1024 for t in inputs
    )


def full_weights(layer, x, width, nv):
    import torch_npu

    k = x.shape[1]
    if not (64 <= k <= 65472 and k % 64 == 0 and not layer.gqa_interleaved_layout):
        return None
    separate = hasattr(layer, "in_proj_qkv")
    qkv = layer.in_proj_qkv if separate else layer.in_proj_qkvz
    z = layer.in_proj_z if separate else qkv
    ba = layer.in_proj_ba
    if (
        not dynamic(qkv)
        or not dynamic(z)
        or ba.bias is not None
        or ba.weight.dtype != torch.bfloat16
        or ba.weight.device != x.device
    ):
        return None
    size = nv * 128
    for proj, n in ((qkv, width), (z, size)):
        w = proj.weight
        n = n if separate else width + size
        if (
            w.dtype != torch.int8
            or w.device != x.device
            or w.shape != (k, n)
            or w.storage_offset()
            or not w.is_contiguous()
            or torch_npu.get_npu_format(w) != 29
            or proj.weight_scale.dtype not in (torch.bfloat16, torch.float32)
            or proj.weight_scale.shape != (n,)
            or proj.weight_scale.device != x.device
        ):
            return None
    w = ba.weight.detach()
    if torch_npu.get_npu_format(w) not in (0, 2):
        w = torch_npu.npu_format_cast(w, 2)
    if w.shape[0] == k:
        w = w.t()
    if layer.disable_tp_for_ba_proj and layer.tp_size > 1:
        if w.shape != (2 * layer.num_v_heads, k):
            return None
        start = layer.tp_rank * nv
        w = torch.cat([part[start : start + nv] for part in w.chunk(2)])
    if w.shape != (2 * nv, k):
        return None
    return (qkv.weight, qkv.weight_scale[:width].float(), z.weight, z.weight_scale[-size:].float(), w.contiguous())


def full_pages(meta, rows):
    if meta.num_prefills or rows > 1024 or (meta.num_decodes and meta.num_spec_decodes):
        return None
    if meta.num_spec_decodes:
        c = meta.spec_decode_metadata.spec_causal_conv1d
        pages, accepted = c.cache_indices, c.num_accepted_tokens
    elif meta.num_decodes:
        c = meta.non_spec_decode_metadata.causal_conv1d
        pages = c.cache_indices[: c.query_start_loc.numel() - 1].reshape(c.query_start_loc.numel() - 1, -1)[:, :1]
        accepted = None
    else:
        return None
    if 1 <= pages.shape[0] <= 64:
        return pages, c.query_start_loc, accepted
    return None


def with_stock_layout(layer, meta, original, *args):
    """Keep the persistent bank in [K,V] across an isolated Ascend [V,K] step."""
    ssm = layer.kv_cache[1]
    if ssm.ndim != 4 or ssm.shape[-2:] != (128, 128):
        return original(layer, *args)
    pages = []
    for name in ("spec_state_indices_tensor", "non_spec_state_indices_tensor", "prefill_state_indices"):
        ids = getattr(meta, name, None)
        if isinstance(ids, torch.Tensor):
            pages.append(ids.reshape(-1))
    if not pages:
        return original(layer, *args)
    # Repeated padding IDs select the same value. Include only valid bank
    # locations without a device-to-host read or dynamic-size unique().
    ids = torch.cat(pages).long().clamp(0, len(ssm) - 1)

    def transpose():
        active = ssm.index_select(0, ids).transpose(-2, -1).contiguous()
        ssm.index_copy_(0, ids, active)

    transpose()
    try:
        return original(layer, *args)
    finally:
        transpose()


def install_gdn(provider, qwen):
    import torch_npu
    from infer_ops.ops import gdn
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture, is_breakable_cudagraph_enabled
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import direct_register_custom_op
    from vllm_ascend.ops.gdn import _get_packed_conv_weights
    from vllm_ascend.ops.gdn_attn_builder import AscendGDNAttentionMetadataBuilder

    if not all(provider.has(op) for op in ("MegaGdnMtpDecode", "MegaGdnPrefillOp")):
        return
    from .extra import vendor_for
    from .standalone import dense_decode, install_chunk

    gdn.initialize(provider.path)
    vendor = vendor_for(provider)
    if vendor is not None and provider.has("MegaChunkGdn"):
        install_chunk(vendor)
    decode = vendor if provider.has("MegaGdnDecode") else None
    full = getattr(gdn, "has_full_decode", lambda: False)()
    target = qwen._GDN_PATCH_TARGET
    fallback = target.forward

    @hook(AscendGDNAttentionMetadataBuilder, "build")
    def build(original, builder, *args, **kwargs):
        meta = original(builder, *args, **kwargs)
        mark_spec_prefix(meta, getattr(builder, "spec_sequence_masks_cpu", None))
        meta._turbo_gdn_batch = None
        return meta

    def core(x: torch.Tensor, layer_name: str) -> torch.Tensor:
        ctx = get_forward_context()
        layer = ctx.no_compile_layers[layer_name]
        nv = layer.num_v_heads // layer.tp_size
        width = (2 * layer.key_dim + layer.value_dim) // layer.tp_size
        if ctx.attn_metadata is None:
            gdn.prepare_device(x.device, conv_dim=width, nv=nv)
            # The GDN extension records the underlying tensor storage on
            # the stream. Reuse launch buffers across layers, as in MegaGDN.
            _prefill_buffers(x.device, torch.npu.current_stream(x.device), layer._turbo_rows, width, nv)
            layer._turbo_full = full_weights(layer, x, width, nv) if full else None
            # Profile the original projections too, before KV sizing.
            return fallback(layer, x)
        meta = ctx.attn_metadata[layer_name]
        conv, ssm = layer.kv_cache
        weight = _get_packed_conv_weights(layer)
        _, valid, q, plan = _batch_plan(meta, x.device)
        if not (
            valid
            and valid_bank(conv, ssm, x.device, width, nv, q)
            and weight.shape == (4, width)
            and weight.dtype == layer.norm.weight.dtype == torch.bfloat16
            and layer.norm.weight.shape == (128,)
            and layer.dt_bias.shape == layer.A_log.shape == (nv,)
        ):
            return with_stock_layout(layer, meta, fallback, x)
        state = weight, conv, _fp32(layer, "A_log"), _fp32(layer, "dt_bias"), ssm, layer.norm.weight
        shape = (x.shape[0], nv, 128)
        weights = getattr(layer, "_turbo_full", None)
        pages = full_pages(meta, x.shape[0]) if weights is not None else None
        if pages is not None:
            result = x.new_zeros(shape)
            quant, scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
            gdn.mega_gdn_full_decode(
                quant, scale.flatten(), x, *weights, *state[:5], *pages, state[-1], global_null=True, out=result
            )
        else:
            inputs = project_gdn(layer, x)
            buffers = None
            if meta.num_prefills and x.size(0) <= layer._turbo_rows and not _small_prefill(inputs, x.size(0)):
                buffers = _prefill_buffers(x.device, torch.npu.current_stream(x.device), layer._turbo_rows, width, nv)
            # Pure prefill has no decode segment aliasing the start of scratch.
            # Its result is consumed by out_proj on this stream before the next
            # layer reuses scratch. Keep mixed batches and padded tails separate.
            reuse = (
                buffers is not None and not meta.num_spec_decodes and not meta.num_decodes
                and plan[0] == x.size(0)
            )
            result = buffers[-1][:x.size(0)].zero_() if reuse else x.new_zeros(shape)
            if not dense_decode(decode, meta, inputs, state, result):
                run_paged_gdn(gdn, meta, inputs, state, result, buffers, plan=plan, reuse_out=reuse)
        return layer.out_proj(result.flatten(1))[0]

    # Breakable graphs replay Python segments with caller-owned stable buffers.
    # Standard graphs can consume the projection directly without a hidden copy.
    inplace = is_breakable_cudagraph_enabled()
    if inplace:
        def core_into(x: torch.Tensor, out: torch.Tensor, layer_name: str) -> None:
            out.copy_(core(x, layer_name))

        direct_register_custom_op(
            op_name="infer_turbo_paged_gdn", op_func=eager_break_during_capture(core_into), mutates_args=["out"]
        )
    else:
        def fake_core(x, layer_name):
            return torch.empty_like(x)

        direct_register_custom_op(
            op_name="infer_turbo_paged_gdn", op_func=core, mutates_args=[], fake_impl=fake_core
        )

    @hook(target, "__init__")
    def init(original, layer, config, vllm_config, *args, **kwargs):
        original(layer, config, vllm_config, *args, **kwargs)
        layer._turbo_gdn = supported(layer, vllm_config)
        layer._turbo_rows = vllm_config.scheduler_config.max_num_batched_tokens

    @hook(target, "forward")
    def forward(original, self, hidden_states, output=None):
        if not getattr(self, "_turbo_gdn", False):
            return original(self, hidden_states, output)
        if not bf16(hidden_states, self.hidden_size):
            metadata = get_forward_context().attn_metadata
            if metadata is not None and hidden_states.device.type == "npu":
                return with_stock_layout(self, metadata[self.prefix], original, hidden_states, output)
            return original(self, hidden_states, output)
        if inplace:
            result = torch.empty_like(hidden_states)
            torch.ops.vllm.infer_turbo_paged_gdn(hidden_states, result, self.prefix)
        else:
            result = torch.ops.vllm.infer_turbo_paged_gdn(hidden_states, self.prefix)
        if output is not None:
            output[: result.size(0)] = result
        return result
