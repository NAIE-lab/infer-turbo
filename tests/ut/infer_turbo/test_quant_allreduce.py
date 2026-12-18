# SPDX-License-Identifier: Apache-2.0
import importlib.util
import os
import unittest
from enum import Enum
from importlib.metadata import distribution
from unittest.mock import MagicMock, patch

import torch
from infer_turbo.platform import BASE_COMMUNICATOR, TURBO_COMMUNICATOR


class TestTurboWheel(unittest.TestCase):
    def test_installed_layout_and_entrypoint(self):
        package = distribution("infer_turbo")
        (entry,) = package.entry_points.select(group="vllm.general_plugins", name="infer_turbo")
        self.assertEqual(entry.load().__module__, "infer_turbo.plugin")
        (early,) = package.entry_points.select(group="vllm.platform_plugins", name="infer_turbo")
        self.assertEqual(early.load().__name__, "register_platform_config")
        files = {str(path).replace("\\", "/") for path in package.files}
        module = TURBO_COMMUNICATOR.rsplit(".", 1)[0]
        self.assertEqual(module.split(".", 1)[1], BASE_COMMUNICATOR.rsplit(".", 1)[0].split(".", 1)[1])
        self.assertIn(module.replace(".", "/") + ".py", files)
        self.assertIn("infer_turbo/ascend_config.py", files)
        self.assertFalse(any(path.startswith("vllm_ascend/") or path.endswith("/quant_allreduce.py") for path in files))

    @classmethod
    def setUpClass(cls):
        # Load the installed numerical implementation in isolation; the CPU job has no CANN.
        name = "infer_turbo.distributed.device_communicators.quantized_all_reduce"
        spec = importlib.util.find_spec(name)
        cls.kernel = importlib.util.module_from_spec(spec)
        stubs = {
            name: MagicMock()
            for name in ("torch_npu", "vllm.logger", "vllm_ascend.device.device_config", "vllm_ascend.device.hardware")
        }
        stubs["vllm_ascend.device.hardware"].AscendDeviceType = Enum("AscendDeviceType", ["A2", "A3"])
        with patch.dict("sys.modules", stubs):
            spec.loader.exec_module(cls.kernel)
        cls.kernel.get_ascend_device_type.return_value = cls.kernel.AscendDeviceType.A2

    def wrapper(self, ranks, min_numel):
        with patch.object(self.kernel.dist, "get_world_size", return_value=ranks):
            return self.kernel.QuantizedAllReduce(object(), min_numel)

    def test_explicit_enable_requires_atlas_a2(self):
        with (
            patch.object(self.kernel, "get_ascend_device_type", return_value=self.kernel.AscendDeviceType.A3),
            self.assertRaisesRegex(RuntimeError, "only validated on"),
        ):
            self.wrapper(4, 16777216)

    def test_split_requires_both_flags_and_tp4(self):
        for runner, flag, size in (("1", None, 4), ("1", "0", 4), ("0", "1", 4), ("1", "1", 2)):
            with self.subTest(runner=runner, flag=flag, size=size), patch.dict(os.environ):
                os.environ["VLLM_USE_V2_MODEL_RUNNER"] = runner
                os.environ.pop("INFER_TURBO_SPLIT_MIXED_AR", None)
                if flag is not None:
                    os.environ["INFER_TURBO_SPLIT_MIXED_AR"] = flag
                wrapper = self.wrapper(size, 256)
                self.assertFalse(wrapper.split_mixed)
                x = torch.empty((8, 64), dtype=torch.bfloat16)
                with patch.object(wrapper, "_mixed_boundary") as inspect, patch.object(wrapper, "_reduce") as reduce:
                    self.assertIs(wrapper.all_reduce(x), reduce.return_value)
                    inspect.assert_not_called()
                    reduce.assert_called_once_with(x)

    def test_near_full_step_with_verification_only(self):
        from types import SimpleNamespace as NS
        cfg = NS(scheduler_config=NS(max_num_batched_tokens=21504),
                 speculative_config=NS(num_speculative_tokens=5))
        ctx = NS(attn_metadata={})
        mod = NS(is_forward_context_available=lambda: True, get_forward_context=lambda: ctx)
        with patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "1", "INFER_TURBO_SPLIT_MIXED_AR": "1"}), patch.dict(
            "sys.modules", {"vllm.config.vllm": NS(get_current_vllm_config_or_none=lambda: cfg),
                            "vllm.forward_context": mod}
        ):
            wrapper = self.wrapper(4, 256)
            self.assertEqual(wrapper.full_step_limit, 19456)
            self.assertEqual(wrapper.decode_rows, 6)
            for ends, want in [
                ([6, 12, 20492], 0), ([1, 20481], 0), ([6, 19462], 6),
                ([6, 258, 20738], 258), ([6, 12, 8204], 12), ([6, 10758, 21000], 0),
            ]:
                ctx.attn_metadata["layer"] = NS(actual_seq_lengths_q=ends)
                self.assertEqual(wrapper._mixed_boundary(ends[-1]), want)
            self.assertEqual(wrapper.full_step_bypasses, 2)
            cfg.speculative_config = None
            self.assertEqual(self.wrapper(4, 256).decode_rows, 1)

    def test_mixed_row_layout(self):
        cut = self.kernel.QuantizedAllReduce._boundary
        self.assertEqual(cut([6, 12, 112, 312], 312), 112)
        self.assertEqual(cut([4608, 14336], 14336), 4608)
        for ends in (None, [], [312], [100, 211, 312], [112, 312],
                     [0, 312], [40, 40, 312], [2, 300], [6, 33.0, 312],
                     [6, torch.tensor(312)], [90, 95, 99, 210, 312]):
            self.assertEqual(cut(ends, 312), 0)

    def test_split_preserves_input_and_row_order(self):
        from types import SimpleNamespace
        with patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "1", "INFER_TURBO_SPLIT_MIXED_AR": "1"}):
            with patch.dict("sys.modules", {"vllm.config.vllm": SimpleNamespace(
                get_current_vllm_config_or_none=lambda: None
            )}):
                wrapper = self.wrapper(4, 256)
            self.assertTrue(wrapper.split_mixed)
            self.assertFalse(self.wrapper(8, 256).split_mixed)
        x = torch.arange(6 * 64).reshape(6, 64).to(torch.bfloat16)
        backup = x.clone()
        ctx = SimpleNamespace(attn_metadata={"skip": None, "a": SimpleNamespace(actual_seq_lengths_q=[2, 6])})
        mod = SimpleNamespace(is_forward_context_available=lambda: True, get_forward_context=lambda: ctx)

        def emulate(chunk):
            if chunk.shape[0] == 2:
                return chunk.add_(1)
            return chunk * 2

        with patch.dict("sys.modules", {"vllm.forward_context": mod}), patch.object(
            wrapper, "_reduce", side_effect=emulate
        ) as reduce:
            y = wrapper.all_reduce(x)
            self.assertTrue(torch.equal(x, backup))
            self.assertTrue(torch.equal(y, torch.cat((x[:2] + 1, x[2:] * 2))))
            self.assertEqual(wrapper.mixed_splits, 1)
            self.assertEqual(reduce.call_count, 2)
            for metadata in (None, {}, {"a": SimpleNamespace(actual_seq_lengths_q=[4, 6])}):
                ctx.attn_metadata = metadata
                self.assertTrue(torch.equal(wrapper.all_reduce(x), x * 2))
            self.assertEqual(wrapper.mixed_splits, 1)
            self.assertEqual(reduce.call_count, 5)

    def test_bf16_fallback(self):
        for ranks, shape, dtype, threshold in [
            (16, (4, 64), torch.bfloat16, 1),
            (4, (1, 64), torch.bfloat16, 65),
            (4, (8, 32), torch.bfloat16, 1),
            (4, (64,), torch.bfloat16, 1),
            (4, (4, 64), torch.float32, 1),
        ]:
            with self.subTest(ranks=ranks, shape=shape, dtype=dtype):
                wrapper = self.wrapper(ranks, threshold)
                x = torch.ones(shape, dtype=dtype)
                with patch.object(self.kernel.dist, "all_reduce") as collective:
                    self.assertIs(wrapper.all_reduce(x), x)
                collective.assert_called_once_with(x, group=wrapper.group)
                self.assertEqual(wrapper.quantized_calls, 0)

    def test_tp2_tp4_tp8_max_sum_and_out_of_place_result(self):
        for ranks in (2, 4, 8):
            with self.subTest(ranks=ranks):
                self.check_quantized_sum(ranks)

    def check_quantized_sum(self, ranks):
        x = torch.tensor([1.0, -1.0, 0.0, 2.0] * 16, dtype=torch.bfloat16).repeat(4, 1)
        wrapper = self.wrapper(ranks, x.numel())
        dtypes = []

        def collective(tensor, op=None, group=None):
            self.assertIs(group, wrapper.group)
            dtypes.append(tensor.dtype)
            if op == self.kernel.dist.ReduceOp.MAX:
                return
            self.assertLessEqual(tensor.abs().max().item(), 127 // ranks)
            tensor.mul_(ranks)

        def quantize(tensor, scale, offset, dtype, axis, div_mode):
            self.assertEqual((offset, dtype, axis, div_mode), (None, torch.int8, 1, True))
            return (tensor.float() / scale).round().to(dtype)

        self.kernel.torch_npu.npu_quantize.side_effect = quantize
        self.kernel.torch_npu.npu_anti_quant.side_effect = lambda q, s, dst_dtype: (q.float() * s).to(dst_dtype)
        original = x.clone()
        with patch.object(self.kernel.dist, "all_reduce", side_effect=collective):
            result = wrapper.all_reduce(x)
        self.assertEqual(dtypes, [torch.float32, torch.int8])
        self.assertEqual(wrapper.quantized_calls, 1)
        self.assertNotEqual(result.data_ptr(), x.data_ptr())
        torch.testing.assert_close(x, original)
        torch.testing.assert_close(result, original * ranks)


if __name__ == "__main__":
    unittest.main()
