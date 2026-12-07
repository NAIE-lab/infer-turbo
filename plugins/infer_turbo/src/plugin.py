# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin entry point."""

from infer_turbo.platform import register_communicator


def register_platform_config() -> None:
    """Spawned engine cores validate Ascend settings before loading general plugins."""
    from infer_turbo.ascend_config import register_config

    register_config()
    # Returning None keeps the upstream Ascend platform as the only provider.


def register() -> None:
    register_platform_config()
    register_communicator()
