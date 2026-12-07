# SPDX-License-Identifier: Apache-2.0
"""Verify the v0.30.0 EngineCore configuration path in a fresh interpreter."""

import subprocess
import sys
import unittest


class TestSpawnConfig(unittest.TestCase):
    def test_schema_available_before_general_plugins(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
from vllm.platforms import current_platform
assert type(current_platform).__name__ == "NPUPlatform"
from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig
base = {"sparse_kv_offload_config": SparseKVOffloadConfig()}
assert not AscendConfig(**base).quantized_all_reduce_config.enable
opts = AscendConfig(**base, quantized_all_reduce_config={"enable": True}).quantized_all_reduce_config
assert opts.enable and opts.min_numel == 16777216
""",
            ],
            check=True,
            timeout=120,
        )


if __name__ == "__main__":
    unittest.main()
