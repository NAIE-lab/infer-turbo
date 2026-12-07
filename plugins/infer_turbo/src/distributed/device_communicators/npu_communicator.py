# SPDX-License-Identifier: Apache-2.0
import torch
from infer_turbo.distributed.device_communicators.quantized_all_reduce import QuantizedAllReduce
from vllm.logger import init_logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.device_communicators.npu_communicator import NPUCommunicator

logger = init_logger(__name__)


class TurboNPUCommunicator(NPUCommunicator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        options = get_ascend_config().quantized_all_reduce_config
        self.quantized_ar = None
        if options.enable and self.world_size > 1:
            self.quantized_ar = QuantizedAllReduce(self.device_group, options.min_numel)
            if self.quantized_ar.supported:
                logger.info_once(
                    "Quantized AllReduce enabled (min_numel=%d, max_q=%d).", options.min_numel, self.quantized_ar.max_q
                )

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if self.quantized_ar is not None:
            return self.quantized_ar.all_reduce(input_)
        return super().all_reduce(input_)
