# SPDX-License-Identifier: Apache-2.0
"""Opt-in FCFS admission for long-generation bursts and mixed prefills."""
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from infer_turbo.latency import BalancedScheduler


class PrefillScheduler(BalancedScheduler):
    """Protect short decodes while admitting whole long-output prompts.

    The native scheduler retains control over KV admission, Mamba alignment,
    speculative slots, prefix hits and preemption. No worker I/O is needed.
    """

    _long_generation = 2048
    _long_prompt = 2048

    def schedule(self, throttle_prefills: bool = False):
        if (throttle_prefills or self.parallel_config.data_parallel_size != 1
                or self.parallel_config.pipeline_parallel_size != 1
                or self.skipped_waiting):
            self._deferred_steps = 0
            return AsyncScheduler.schedule(self, throttle_prefills)

        first = self.waiting.peek_request() if self.waiting else None
        if first is not None and first.max_tokens >= self._long_generation:
            self._deferred_steps = 0
            if (self._long_prompt <= first.num_prompt_tokens <= self.max_num_scheduled_tokens
                    and len(self.waiting) > 1
                    and not any(r.is_prefill_chunk for r in self.running)):
                # A packed step can split the next prompt and leave the first
                # response waiting behind a second long prefill. Limit only
                # new admissions. This still permits every active decode.
                old = self.max_num_running_reqs
                self.max_num_running_reqs = min(old, len(self.running) + 1)
                try:
                    return AsyncScheduler.schedule(self)
                finally:
                    self.max_num_running_reqs = old
            return AsyncScheduler.schedule(self)

        # Keep the two-step policy when the queue head fills the step by
        # itself. Otherwise protect at most one step before the next chunk.
        if first is not None and (
            first.num_prompt_tokens > self.max_num_scheduled_tokens - self._long_prompt
        ):
            return super().schedule()
        if first is None and not any(r.is_prefill_chunk for r in self.running):
            self._deferred_steps = 0
            return AsyncScheduler.schedule(self)
        old_steps = self._max_deferrals
        self._max_deferrals = 1
        try:
            return super().schedule()
        finally:
            self._max_deferrals = old_steps
