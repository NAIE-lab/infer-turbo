# SPDX-License-Identifier: Apache-2.0
"""Qwen GDN on the xllm_ops paged [K, V] recurrent-state ABI."""

from functools import cache, wraps
from inspect import Parameter, signature
from threading import Lock

import torch

_warmup_lock = Lock()
_SSM_DTYPES = (torch.bfloat16, torch.float32)
_PREFILL_TILE_ROWS = 8192


@cache
def _prefill_buffers(device, stream, rows, conv_dim, nv):
    # xllm_ops records every launch tensor on the NPU stream. Keep the
    # large launch tensors alive and reuse them in stream order across layers.
    shapes = ((rows, conv_dim), (rows, nv), (rows, nv), (rows, nv, 128), (rows, nv, 128))
    return tuple(torch.empty(shape, dtype=torch.bfloat16, device=device) for shape in shapes)


@cache
def _reserve_workspace(device, conv_dim, nv):
    import xllm_ops

    if conv_dim is None:
        xllm_ops.prepare_device(device)
        return
    xllm_ops.prepare_device(device, conv_dim=conv_dim, nv=nv)


def _prepare_device(device, conv_dim, nv, prefill_rows):
    if device.type in ("cpu", "meta"):
        return
    if device.index is None:
        device = torch.device(device.type, torch.npu.current_device())
    with _warmup_lock:
        _reserve_workspace(device, conv_dim, nv)
        if device.type == "npu" and conv_dim is not None:
            _prefill_buffers(device, torch.npu.current_stream(device), prefill_rows, conv_dim, nv)


def _prefill_groups(meta):
    """Keep whole sequences together and rebase offsets once for all layers."""
    starts = meta.non_spec_prefill_metadata.chunk.cu_seqlens_host
    first = 0
    while first < len(starts) - 1:
        last = first + 1
        while last < len(starts) - 1 and starts[last + 1] - starts[first] <= _PREFILL_TILE_ROWS:
            last += 1
        begin, end = starts[first], starts[last]
        if end > begin:
            offsets = meta.prefill_query_start_loc[first:last + 1]
            if begin:
                offsets = offsets - begin
            chunks = sum((starts[i + 1] - starts[i] + 127) // 128 for i in range(first, last))
            yield slice(begin, end), slice(first, last), offsets, chunks
        first = last


@cache
def _warmup_builder(base):
    # Ascend builds differ in cache support. Check once per builder class.
    params = signature(base.build).parameters
    supports_cache = "batch_shared_cache" in params or any(
        p.kind == Parameter.VAR_KEYWORD for p in params.values()
    )

    class MegaGDNBuilder(base):
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            if device.type in ("cpu", "meta"):
                return
            shapes = getattr(kv_cache_spec, "shapes", ())
            if shapes and len(shapes) >= 2 and len(shapes[0]) >= 2 and len(shapes[1]) >= 1:
                conv_dim, nv = shapes[0][-1], shapes[1][0]
            else:
                # Older specs can omit shapes. The layer still has the TP-local geometry.
                layers = vllm_config.compilation_config.static_forward_context
                layer = layers.get(layer_names[0]) if layer_names else None
                if layer is None:
                    _prepare_device(device, None, None, 0)
                    return
                conv_dim = (2 * layer.key_dim + layer.value_dim) // layer.tp_size
                nv = layer.num_v_heads // layer.tp_size
            _prepare_device(device, conv_dim, nv, vllm_config.scheduler_config.max_num_batched_tokens)

        def build(self, common_prefix_len, common_attn_metadata, num_accepted_tokens=None,
                  num_decode_draft_tokens_cpu=None, fast_build=False, num_actual_reqs=None,
                  batch_shared_cache=None):
            kwargs = {"batch_shared_cache": batch_shared_cache} if supports_cache else {}
            meta = super().build(common_prefix_len, common_attn_metadata, num_accepted_tokens,
                                 num_decode_draft_tokens_cpu, fast_build, num_actual_reqs, **kwargs)
            if meta.spec_decode_metadata is not None and (meta.num_prefills or meta.num_decodes):
                # Read the builder's CPU mask once per batch. Stable partition
                # is already in input order when all speculative requests lead.
                masks = getattr(self, "spec_sequence_masks_cpu", None)
                leading = masks is not None and masks.device.type == "cpu" and masks[:meta.num_spec_decodes].all().item()
                meta._mega_gdn_spec_prefix = meta.num_spec_decode_tokens if leading else None
            return meta

    return MegaGDNBuilder


def _decode(ops, inputs, state, pages, starts, accepted, out):
    qkv, z, b, a = inputs
    weight, conv, a_log, bias, ssm, norm = state
    width = pages.shape[1]
    if not 1 <= width <= 17 or conv.shape[1] < width + 2:
        raise ValueError(f"MegaGDN needs 1..17 page columns and Q+2 conv rows, got {width}, {conv.shape[1]}")
    # Each launch accepts up to 64 requests. Starts remain absolute offsets
    # into the same packed input/output, including ragged speculative queries.
    for first in range(0, pages.shape[0], 64):
        last = min(first + 64, pages.shape[0])
        ops.mega_gdn_paged_decode(
            qkv, z, b, a, weight, conv, a_log, bias, ssm,
            pages[first:last], starts[first:last + 1],
            None if accepted is None else accepted[first:last],
            norm, global_null=True, out=out,
        )


def _launch_decode(ops, inputs, state, pages, starts, accepted, out, buffers):
    if buffers is None:
        _decode(ops, inputs, state, pages, starts, accepted, out)
        return
    # A few verification tokens can share the storage of an entire 20K
    # projection/output. recordStream tracks the storage, not the view size.
    q, b, a, z, result = (buf[:out.shape[0]] for buf in buffers)
    for dst, src in zip((q, z, b, a), inputs):
        dst.copy_(src)
    result.copy_(out)
    _decode(ops, (q, z, b, a), state, pages, starts, accepted, result)
    out.copy_(result)


def prefill_plan(meta):
    """Form the device page lists once, never by reading an NPU scalar on the host."""
    pages = meta.prefill_state_indices
    read = torch.where(meta.prefill_has_initial_state, pages, -1)
    rows = meta.non_spec_prefill_metadata.chunk.cu_seqlens_host[-1]
    calls = tuple(
        (tokens, read[requests], pages[requests], offsets, chunks)
        for tokens, requests, offsets, chunks in _prefill_groups(meta)
    )
    return rows, calls


def run_paged_gdn(ops, meta, inputs, state, out, prefill_buffers=None, *, plan=None, reuse_out=False):
    """Dispatch the partitions produced by the Ascend v0.30.0 GDN builder."""
    spec = meta.spec_decode_metadata
    mixed_spec = spec is not None and (meta.num_prefills > 0 or meta.num_decodes > 0)
    prefix = getattr(meta, "_mega_gdn_spec_prefix", None) if mixed_spec else None
    if spec is not None:
        conv_meta = spec.spec_causal_conv1d
        if prefix is not None:
            spec_inputs, spec_out = tuple(t[:prefix] for t in inputs), out[:prefix]
        elif mixed_spec:
            indices = meta.spec_token_indx
            spec_inputs = tuple(t.index_select(0, indices) for t in inputs)
            spec_out = out.new_zeros((indices.numel(), *out.shape[1:]))
        else:
            spec_inputs, spec_out = inputs, out
        _launch_decode(ops, spec_inputs, state, conv_meta.cache_indices, conv_meta.query_start_loc,
                       conv_meta.num_accepted_tokens, spec_out, prefill_buffers)
        if not mixed_spec:
            return
        if prefix is not None:
            inputs, non_spec_out = tuple(t[prefix:] for t in inputs), out[prefix:]
        else:
            out.index_copy_(0, indices.long(), spec_out)
            indices = meta.non_spec_token_indx
            inputs = tuple(t.index_select(0, indices) for t in inputs)
            non_spec_out = out.new_zeros((indices.numel(), *out.shape[1:]))
    else:
        non_spec_out = out

    n = meta.num_decode_tokens
    if meta.num_decodes:
        conv_meta = meta.non_spec_decode_metadata.causal_conv1d
        starts = conv_meta.query_start_loc
        decode_inputs, decode_out = inputs, non_spec_out
        if meta.num_prefills:
            starts = starts[:meta.num_decodes + 1]
            decode_inputs = tuple(t[:n] for t in inputs)
            decode_out = non_spec_out[:n]
        pages = conv_meta.cache_indices[:starts.numel() - 1]
        if pages.ndim == 2:
            pages = pages[:, 0]
        _launch_decode(ops, decode_inputs, state, pages.unsqueeze(1), starts, None, decode_out, prefill_buffers)
    if meta.num_prefills:
        if plan is None:
            # Preserve the legacy route's per-call read indices and cached groups.
            groups = getattr(meta, "_mega_gdn_prefill_groups", None)
            if groups is None:
                groups = meta._mega_gdn_prefill_groups = tuple(_prefill_groups(meta))
            rows = meta.non_spec_prefill_metadata.chunk.cu_seqlens_host[-1]
            pages = meta.prefill_state_indices
            read = torch.where(meta.prefill_has_initial_state, pages, -1)
            calls = tuple((t, read[r], pages[r], offsets, chunks) for t, r, offsets, chunks in groups)
        else:
            rows, calls = plan
        if n == 0 and rows == non_spec_out.shape[0] == inputs[0].shape[0]:
            qkv, z, b, a = inputs
            dest = non_spec_out
        else:
            qkv, z, b, a = (t[n:n + rows] for t in inputs)
            dest = non_spec_out[n:n + rows]
        weight, conv, a_log, bias, ssm, norm = state
        result = dest
        if prefill_buffers is not None:
            q_buf, b_buf, a_buf, z_buf, scratch_out = (t[:rows] for t in prefill_buffers)
            qkv, b, a, z = (q_buf.copy_(qkv), b_buf.copy_(b), a_buf.copy_(a), z_buf.copy_(z))
            if not reuse_out:
                scratch_out.copy_(dest)
                result = scratch_out
        for tokens, read, write, offsets, chunks in calls:
            if tokens.start == 0 and tokens.stop == rows:
                tq, tb, ta, tz, target = qkv, b, a, z, result
            else:
                tq, tb, ta, tz, target = qkv[tokens], b[tokens], a[tokens], z[tokens], result[tokens]
            ops.mega_gdn_paged_prefill(
                tq, tb, ta, tz, weight, conv, a_log, bias, read, write, ssm, offsets, norm,
                chunks * z.shape[1], global_null=True, out=target,
            )
        if result is not dest:
            dest.copy_(result)
    if mixed_spec and prefix is None:
        out.index_copy_(0, indices.long(), non_spec_out)


def _mega_gdn(qkv: torch.Tensor, z: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
              out: torch.Tensor, layer_name: str) -> None:
    import xllm_ops
    from vllm.forward_context import get_forward_context
    from vllm.logger import logger
    from vllm_ascend.ops.gdn import _get_packed_conv_weights

    ctx = get_forward_context()
    layer = ctx.no_compile_layers[layer_name]
    if ctx.attn_metadata is None:  # memory profiling, before KV allocation
        _prepare_device(qkv.device, qkv.shape[-1], z.shape[1], layer._mega_gdn_prefill_rows)
        return
    conv, ssm = layer.kv_cache
    weight = _get_packed_conv_weights(layer)
    nv, dim = z.shape[1:]
    if (conv.ndim != 3 or conv.shape[1] < 3 or conv.shape[2] != qkv.shape[1]
            or ssm.shape != (conv.shape[0], nv, dim, dim)
            or conv.stride()[1:] != (qkv.shape[1], 1) or ssm.stride()[1:] != (dim * dim, dim, 1)):
        raise ValueError("MegaGDN requires dense inner conv [W,C] and SSM [NV,K,V] dimensions")
    if (ssm.dtype not in _SSM_DTYPES or any(t.dtype != torch.bfloat16 for t in
            (qkv, z, b, a, conv, weight, layer.norm.weight))):
        raise ValueError("MegaGDN requires BF16 inputs/conv and BF16 or FP32 SSM cache")
    state = weight, conv, layer.A_log.float(), layer.dt_bias.float(), ssm, layer.norm.weight
    meta = ctx.attn_metadata[layer_name]
    buffers = None
    if meta.num_prefills and qkv.device.type == "npu":
        buffers = _prefill_buffers(qkv.device, torch.npu.current_stream(qkv.device),
                                   layer._mega_gdn_prefill_rows, qkv.shape[-1], nv)
    run_paged_gdn(xllm_ops, meta, (qkv, z, b, a), state, out, buffers)
    logger.info_once("infer-turbo MegaGDN active (xllm_ops paged KV), SSM cache dtype=%s", ssm.dtype)


def project_gdn(self, hidden_states):
    if hasattr(self, "in_proj_qkv"):
        qkv, _ = self.in_proj_qkv(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)
        z, _ = self.in_proj_z(hidden_states)
        b, a = self._split_ba_for_tp(ba)
    else:
        packed, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)
        split = getattr(self, "_turbo_split", None)
        parts = split(packed, ba) if split is not None else None
        if parts is not None:
            qkv, z, b, a = parts
        elif self.gqa_interleaved_layout:
            from vllm_ascend.ops.triton.fla.fused_qkvzba_split_reshape import fused_qkvzba_split_reshape_cat

            qkv, z, b, a = fused_qkvzba_split_reshape_cat(
                packed, ba, self.num_k_heads // self.tp_size, self.num_v_heads // self.tp_size,
                self.head_k_dim, self.head_v_dim,
            )
        else:
            qkv, z = packed.split(((2 * self.key_dim + self.value_dim) // self.tp_size,
                                   self.value_dim // self.tp_size), dim=-1)
            b, a = self._split_ba_for_tp(ba)
    z = z.reshape(qkv.shape[0], -1, self.head_v_dim)
    return qkv, z, b, a


def _forward(self, hidden_states, output=None):
    qkv, z, b, a = project_gdn(self, hidden_states)
    out = torch.zeros_like(z, memory_format=torch.contiguous_format)
    torch.ops.vllm.infer_turbo_mega_gdn(qkv, z, b, a, out, self.prefix)
    result, _ = self.out_proj(out.flatten(1))
    if output is not None:
        output[:result.shape[0]] = result
    return result


def install_mega_gdn(qwen_patch):
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.utils.torch_utils import direct_register_custom_op
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.ops.gdn_attn_builder import AscendGDNFusedAttentionBackend

    target = qwen_patch._GDN_PATCH_TARGET
    if target.forward is _forward:
        return
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        raise RuntimeError("INFER_TURBO_ENABLE_MEGA_GDN requires an Atlas A2/A3 worker")
    try:
        import xllm_ops

        xllm_ops.initialize()
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError("Install the xllm_ops wheel built from 8d1e03f on this worker to enable MegaGDN") from exc
    original_init = target.__init__

    @wraps(original_init)
    def init(layer, config, vllm_config, *args, **kwargs):
        original_init(layer, config, vllm_config, *args, **kwargs)
        nk, nv = layer.num_k_heads // layer.tp_size, layer.num_v_heads // layer.tp_size
        parallel = vllm_config.parallel_config
        if (nk not in (1, 2, 4, 8, 16) or nv % nk or not 1 <= nv // nk <= 4
                or layer.num_k_heads % layer.tp_size or layer.num_v_heads % layer.tp_size
                or layer.head_k_dim != 128 or layer.head_v_dim != 128 or layer.conv_kernel_size != 4
                or layer.conv1d.bias is not None or layer.activation not in ("silu", "swish")
                or layer.norm.activation != "silu" or not layer.norm.norm_before_gate or layer.norm.eps != 1e-6):
            raise ValueError("Qwen GDN head geometry, convolution or gated RMSNorm is incompatible with MegaGDN")
        if (parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1
                or vllm_config.kv_transfer_config is not None):
            raise ValueError("MegaGDN requires local GDN state with PCP=DCP=1 and KV transfer disabled")
        conv_dtype, ssm_dtype = layer.get_state_dtype()
        if layer.num_spec > 16 or conv_dtype != torch.bfloat16 or ssm_dtype not in _SSM_DTYPES:
            raise ValueError("MegaGDN requires <=16 draft tokens, BF16 conv cache and BF16 or FP32 SSM cache")
        layer._mega_gdn_prefill_rows = vllm_config.scheduler_config.max_num_batched_tokens

    select_builder = AscendGDNFusedAttentionBackend.get_builder_cls

    @wraps(select_builder)
    def get_builder_cls():
        # Keep the backend identity and the host/device/reuse builder chosen by Ascend.
        return _warmup_builder(select_builder())

    direct_register_custom_op(op_name="infer_turbo_mega_gdn", op_func=eager_break_during_capture(_mega_gdn),
                              mutates_args=["out"])
    target.__init__ = init
    target.forward = _forward
    AscendGDNFusedAttentionBackend.get_builder_cls = staticmethod(get_builder_cls)
