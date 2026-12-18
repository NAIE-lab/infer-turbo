# SPDX-License-Identifier: Apache-2.0
"""Coverage for batch-scoped indices, projection output ownership and fallback."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from infer_turbo.infer_ops import extra, gdn
from infer_turbo.ops.mega_gdn import prefill_plan, project_gdn, run_paged_gdn


def batch():
    return NS(
        num_prefills=2, num_spec_decodes=0, num_decodes=0, num_decode_tokens=0, spec_decode_metadata=None,
        prefill_state_indices=torch.tensor([2, 5], dtype=torch.int32),
        prefill_query_start_loc=torch.tensor([0, 3, 7], dtype=torch.int32),
        prefill_has_initial_state=torch.tensor([True, False]),
        non_spec_prefill_metadata=NS(chunk=NS(cu_seqlens_host=(0, 3, 7))),
        _turbo_gdn_batch=None,
    )


class TestGdnIntegration(unittest.TestCase):
    def test_projection_keeps_main_split_hook_and_fallback(self):
        x = torch.ones(2, 4)
        packed = torch.arange(32).reshape(2, 16)
        ba = torch.arange(4).reshape(2, 2)
        parts = (packed[:, :12], packed[:, 12:], ba[:, :1], ba[:, 1:])
        layer = NS(
            in_proj_qkvz=lambda x: (packed, None), in_proj_ba=lambda x: (ba, None),
            _turbo_split=Mock(return_value=parts), _split_ba_for_tp=Mock(return_value=parts[2:]),
            key_dim=4, value_dim=4, tp_size=1, head_v_dim=4, gqa_interleaved_layout=False,
        )
        for hit in (True, False):
            layer._turbo_split.return_value = parts if hit else None
            qkv, z, b, a = project_gdn(layer, x)
            torch.testing.assert_close((qkv, z.reshape(2, 4), b, a), parts)
            self.assertEqual(layer._split_ba_for_tp.call_count, int(not hit))
        self.assertEqual(layer._turbo_split.call_count, 2)

    def test_batch_plan_lifetime_and_rejection(self):
        meta = batch()
        device = meta.prefill_state_indices.device
        with patch.object(torch, "where", wraps=torch.where) as where:
            first = gdn._batch_plan(meta, device)
            for _ in range(47):
                self.assertIs(first, gdn._batch_plan(meta, device))
            self.assertEqual(where.call_count, 1)
            self.assertEqual(first[3][1][0][1].tolist(), [2, -1])
            meta.prefill_has_initial_state.logical_not_()
            meta._turbo_gdn_batch = None
            self.assertEqual(gdn._batch_plan(meta, device)[3][1][0][1].tolist(), [-1, 5])
            self.assertEqual(where.call_count, 2)
            self.assertFalse(gdn._batch_plan(meta, torch.device("meta"))[1])
            other = batch()
            del other._turbo_gdn_batch
            self.assertIsNot(gdn._batch_plan(other, device), gdn._batch_plan(other, device))
            other.prefill_query_start_loc = other.prefill_query_start_loc.long()
            self.assertFalse(gdn._batch_plan(other, device)[1])

    def test_fp32_update_rebind_and_inference_tensor(self):
        layer = NS(b=torch.ones(2, dtype=torch.bfloat16))
        with torch.no_grad():
            original = gdn._fp32(layer, "b")
            self.assertIs(gdn._fp32(layer, "b"), original)
            layer.b.fill_(4)
            self.assertEqual(gdn._fp32(layer, "b").tolist(), [4, 4])
            layer.b = torch.zeros_like(layer.b)
            self.assertEqual(gdn._fp32(layer, "b").tolist(), [0, 0])
        with torch.inference_mode():
            layer.b = torch.ones(1, dtype=torch.bfloat16)
            gdn._fp32(layer, "b")
            layer.b.fill_(7)
            self.assertEqual(gdn._fp32(layer, "b").item(), 7)
            layer.b = layer.b.float()
            self.assertIs(gdn._fp32(layer, "b"), layer.b)

    def test_short_views_of_large_allocations_still_use_scratch(self):
        small = torch.empty(256, 4096, dtype=torch.bfloat16)
        self.assertTrue(gdn._small_prefill((small,), 256))
        self.assertFalse(gdn._small_prefill((small,), 257))
        self.assertFalse(gdn._small_prefill((small.float(),), 256))
        self.assertFalse(gdn._small_prefill((torch.empty(257, 4096, dtype=torch.bfloat16)[:5],), 5))

    def test_cached_prefill_writes_final_output_once(self):
        m = batch()
        output = torch.empty(10, 1, 2)
        data = tuple(torch.ones_like(output[:7]) * k for k in [3, 4, 5, 6])
        buffers = tuple(torch.empty_like(output) for _ in range(4)) + (output,)
        def run(*args, out, **kwargs):
            self.assertEqual(out.data_ptr(), output.data_ptr())
            self.assertEqual(args[8].tolist(), [2, -1])
            self.assertEqual(args[9].tolist(), [2, 5])
            self.assertEqual(args[13], 2)
            self.assertTrue(torch.all(out == 0))
            out.copy_(args[0] + args[3])
        ops = NS(mega_gdn_paged_prefill=run)
        plan = prefill_plan(m)
        for _ in range(2):
            output.fill_(17)
            run_paged_gdn(ops, m, data, (None,)*6, output[:7].zero_(), buffers, plan=plan, reuse_out=True)
            self.assertTrue(torch.all(output[:7] == 7))
            self.assertTrue(torch.all(output[7:] == 17))

    def test_tiled_plan_offsets_and_padding(self):
        m = batch()
        m.prefill_query_start_loc = torch.tensor([0, 8192, 8194], dtype=torch.int32)
        m.non_spec_prefill_metadata.chunk.cu_seqlens_host = [0, 8192, 8194]
        rows, calls = prefill_plan(m)
        self.assertEqual(rows, 8194)
        self.assertEqual([(r.tolist(), w.tolist(), off.tolist(), n) for _, r, w, off, n in calls],
                         [([2], [2], [0, 8192], 64), ([-1], [5], [0, 2], 1)])
        out = torch.zeros(8200, 1, 2)
        inp = torch.arange(8200).view(-1,1,1).expand_as(out)
        def check(*args, out, **kw):
            expected = [2] if len(out) == 8192 else [-1]
            self.assertEqual(args[8].tolist(), expected)
            out.copy_(args[0])
        ops = NS(mega_gdn_paged_prefill=check)
        for plan in (None, (rows, calls)):
            out.zero_()
            run_paged_gdn(ops, m, (inp,)*4, (None,)*6, out, plan=plan)
            torch.testing.assert_close(out[:8194], inp[:8194].float())
        torch.testing.assert_close(out[:8194], inp[:8194].float())
        self.assertTrue(torch.all(out[8194:] == 0))

    def test_mixed_prefix_plan_keeps_spec_and_tail(self):
        m = batch()
        m.num_spec_decodes = 1
        m._mega_gdn_spec_prefix = 2
        m.spec_decode_metadata = NS(spec_causal_conv1d=NS(
            cache_indices=torch.tensor([[1, 0]]), query_start_loc=torch.tensor([0, 2]),
            num_accepted_tokens=torch.tensor([1])))
        inp = torch.arange(11, dtype=torch.bfloat16).reshape(11,1,1)
        out = torch.zeros_like(inp)
        ops = NS(mega_gdn_paged_prefill=lambda *a,out,**kw:out.copy_(a[0]+20),
                 mega_gdn_paged_decode=lambda *a,out,**kw:out.copy_(a[0]+10))
        state = (None, torch.empty(6, 4, 1), None, None, None, None)
        for buffers in (None, tuple(torch.empty_like(inp) for _ in range(5))):
            out.zero_()
            run_paged_gdn(ops, m, (inp,)*4, state, out, buffers, plan=prefill_plan(m))
            self.assertEqual(out.flatten().tolist(), [10,11,22,23,24,25,26,27,28,0,0])

    def test_graph_output_ownership_and_stock_fallback(self):
        for inplace in [False, True]:
            class Layer:
                def __init__(self, config, vllm_config): pass
                def forward(self, x, output=None): return x+7
            class Builder:
                def build(self): return batch()
            register = Mock()
            layer = Layer(None, None)
            layer.hidden_size = 16
            layer.prefix = "test"
            layer.tp_size = 1
            layer.num_v_heads = 1
            layer.key_dim = layer.value_dim = 128
            layer._turbo_gdn = True
            layer.kv_cache = (torch.empty(0), torch.empty(0))
            ctx = NS(no_compile_layers={"test":layer}, attn_metadata={"test":batch()})
            mods = {
                "torch_npu": NS(),
                "infer_ops.ops": NS(gdn=NS(initialize=Mock())),
                "vllm.compilation.breakable_cudagraph": NS(
                    eager_break_during_capture=lambda op:op, is_breakable_cudagraph_enabled=lambda:inplace),
                "vllm.forward_context": NS(get_forward_context=lambda:ctx),
                "vllm.utils.torch_utils": NS(direct_register_custom_op=register),
                "vllm_ascend.ops.gdn": NS(_get_packed_conv_weights=lambda _:None),
                "vllm_ascend.ops.gdn_attn_builder": NS(AscendGDNAttentionMetadataBuilder=Builder),
            }
            with patch.dict(sys.modules,mods), patch.object(extra,"vendor_for",return_value=None):
                gdn.install_gdn(NS(has=lambda _:True,path="gdn"),NS(_GDN_PATCH_TARGET=Layer))
            kw = register.call_args.kwargs
            self.assertEqual(kw['mutates_args'], ['out'] if inplace else [])
            x = torch.ones(2,16)
            with patch.object(gdn,'bf16',return_value=True), patch.object(
                    torch.ops.vllm, "infer_turbo_paged_gdn", kw["op_func"], create=True):
                buf = torch.zeros(3,16)
                y = layer.forward(x,buf)
                torch.testing.assert_close(y,x+7)
                torch.testing.assert_close(buf[:2],y)
                self.assertTrue(torch.all(buf[2] == 0))
                if not inplace:
                    self.assertEqual(kw['fake_impl'](x,'test').shape,x.shape)
