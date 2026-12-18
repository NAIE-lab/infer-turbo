# SPDX-License-Identifier: Apache-2.0
"""Opt-in latency policy for the vLLM Ascend 0.30 V2 async scheduler."""
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class LatencyScheduler(AsyncScheduler):
    """Keep FCFS. Give a new decode at most four steps before more long prompts."""

    _deferred_steps = 0
    _max_deferrals = 4
    _fresh_tokens = 12

    def schedule(self, throttle_prefills: bool = False):
        if (throttle_prefills or self.parallel_config.data_parallel_size != 1
                or self.parallel_config.pipeline_parallel_size != 1):
            return super().schedule(throttle_prefills)
        # Consult only scheduler-side metadata. Leave pure decode to vLLM.
        pending = self.waiting or self.skipped_waiting
        mixed = any(r.is_prefill_chunk for r in self.running)
        if not pending and not mixed:
            self._deferred_steps = 0
            return super().schedule()
        first = pending.peek_request() if pending else None
        long_wait = first is not None and first.num_prompt_tokens >= 2048
        guard = (mixed or long_wait) and self._deferred_steps < self._max_deferrals and any(
            not r.is_prefill_chunk and r.num_output_tokens < self._fresh_tokens for r in self.running
        )
        if guard:
            self._deferred_steps += 1
            bound = self.prefill_capacity_bound
            self.prefill_capacity_bound = False
            try:
                return super().schedule(throttle_prefills=True)
            finally:
                self.prefill_capacity_bound = bound
        self._deferred_steps = 0
        if long_wait and not mixed and len(pending) > 1:
            limit = self.max_num_scheduled_tokens
            # Limit the next admission to one long prompt plus a full draft
            # per running request. The base scheduler handles cached prefixes.
            cap = first.num_prompt_tokens + len(self.running) * (1 + self.num_spec_tokens)
            if limit // 2 < first.num_prompt_tokens < limit and cap < limit:
                self.max_num_scheduled_tokens = cap
                try:
                    return super().schedule()
                finally:
                    self.max_num_scheduled_tokens = limit
        return super().schedule()


class BalancedScheduler(LatencyScheduler):
    """Bound prefill deferral to two steps for a smaller first-token cost."""

    _max_deferrals = 2
    _fresh_tokens = 6
