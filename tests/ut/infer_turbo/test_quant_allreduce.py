# SPDX-License-Identifier: Apache-2.0
import importlib.util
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
