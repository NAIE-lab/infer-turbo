"""Validate opt-in scheduling without importing a torch runtime."""
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


class Queue(list):
    def peek_request(self):
        return self[0]


class Stub:
    def __init__(self):
        self.parallel_config = NS(data_parallel_size=1, pipeline_parallel_size=1)
        self.num_spec_tokens = 5
        self.prefill_capacity_bound = True
        self.max_num_scheduled_tokens = 21504
        self.max_num_running_reqs = 8
        self.running, self.waiting, self.skipped_waiting = [], Queue(), Queue()
        self.fail = False

    def schedule(self, throttle_prefills=False):
        if self.fail:
            raise RuntimeError("failed step")
        return (throttle_prefills, self.max_num_running_reqs,
                self.max_num_scheduled_tokens, self.prefill_capacity_bound)


def module(name):
    path = Path(__file__).resolve().parents[3] / "src" / (name + ".py")
    if not path.is_file():
        path = find_spec("infer_turbo." + name).origin
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def request(prompt=8192, output=8192, generated=0, chunk=False):
    return NS(num_prompt_tokens=prompt, max_tokens=output, num_output_tokens=generated,
              is_prefill_chunk=chunk, num_computed_tokens=0)


class TestPrefillPolicy(unittest.TestCase):
    def setUp(self):
        with patch.dict(sys.modules, {
            "vllm.v1.core.sched.async_scheduler": NS(AsyncScheduler=Stub)
        }):
            sys.modules["infer_turbo.latency"] = module("latency")
            self.s = module("prefill_policy").PrefillScheduler()
        self.native = (False, 8, 21504, True)

    def test_long_queue(self):
        q = [request(), request()]
        self.s.waiting.extend(q)
        self.s.running.append(request())
        self.assertEqual(self.s.schedule(), (False, 2, 21504, True))
        self.assertEqual(self.s.waiting, q)
        self.assertEqual(self.s.max_num_running_reqs, 8)
        self.s.running *= 8
        self.assertEqual(self.s.schedule(), self.native)

    def test_no_new_limit(self):
        self.assertEqual(self.s.schedule(), self.native)
        self.s.waiting.append(request())
        self.assertEqual(self.s.schedule(), self.native)
        self.s.waiting *= 2
        self.s.running.append(request(chunk=True))
        self.assertEqual(self.s.schedule(), self.native)
        self.s.running.clear()
        for n in (1024, 32768):
            self.s.waiting[0].num_prompt_tokens = n
            self.assertEqual(self.s.schedule(), self.native)

    def test_delegation(self):
        self.s.waiting.extend([request(), request()])
        self.assertEqual(self.s.schedule(True), (True, 8, 21504, True))
        for k in ("data_parallel_size", "pipeline_parallel_size"):
            setattr(self.s.parallel_config, k, 2)
            self.assertEqual(self.s.schedule(), self.native)
            setattr(self.s.parallel_config, k, 1)
        self.s.skipped_waiting.append(request())
        self.assertEqual(self.s.schedule(), self.native)

    def test_restore_on_exception(self):
        for n in (8192, 64):
            self.s.waiting[:] = [request(8192, n), request(8192, n)]
            self.s.running[:] = [request(4096, n)]
            self.s.fail = True
            with self.assertRaises(RuntimeError):
                self.s.schedule()
            self.assertEqual(self.s.max_num_running_reqs, 8)
            self.assertEqual(self.s.max_num_scheduled_tokens, 21504)
            self.assertTrue(self.s.prefill_capacity_bound)

    def test_old_policy_unchanged(self):
        self.s.waiting.append(request(20480, 300))
        self.s.running.append(request(20480, 300))
        self.assertEqual([self.s.schedule()[0] for _ in range(3)], [True, True, False])
        self.assertTrue(self.s.prefill_capacity_bound)

    def test_one_step_for_shared_budget(self):
        self.s.waiting.append(request(10240, 64))
        self.s.running.append(request(8128, 128))
        self.assertEqual([self.s.schedule()[0] for _ in range(2)], [True, False])
        self.assertEqual(self.s._max_deferrals, 2)
        self.s.running[0].num_output_tokens = 6
        self.assertEqual(self.s.schedule(), self.native)
        self.s.running.append(request(10240, 128, chunk=True))
        self.s.waiting.clear()
        self.s.running[0].num_output_tokens = 0
        self.assertEqual([self.s.schedule()[0] for _ in range(2)], [True, False])
