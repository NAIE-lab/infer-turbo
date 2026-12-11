# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin entry point."""

import os

from infer_turbo.platform import register_communicator


def register_platform_config() -> None:
    """Spawned engine cores validate Ascend settings before loading general plugins."""
    from infer_turbo.ascend_config import register_config

    register_config()
    # Returning None keeps the upstream Ascend platform as the only provider.


def register() -> None:
    register_platform_config()
    register_communicator()
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "1":
        if os.environ.get("INFER_TURBO_ENABLE_GDN_REUSE") == "1":
            from infer_turbo.gdn_ops import register_gdn

            register_gdn()
        if os.environ.get("INFER_TURBO_ENABLE_FA3") == "1":
            from infer_turbo.fa3_ops import register_fa3

            register_fa3()
