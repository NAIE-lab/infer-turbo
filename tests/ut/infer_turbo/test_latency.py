"""Exercise the opt-in scheduler against a minimal AsyncScheduler interface."""
import sys
import types
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace as NS
from importlib.util import spec_from_file_location, module_from_spec

class Queue(list):
    def peek_request(self):
        return self[0]

class Stub:
    def __init__(self):
        self.parallel_config = NS(data_parallel_size=1,pipeline_parallel_size=1)
        self.num_spec_tokens = 5
        self.prefill_capacity_bound = True
        self.max_num_scheduled_tokens = 32768
        self.running, self.waiting, self.skipped_waiting = [], Queue(), Queue()
        self.fail = False

    def schedule(self, throttle_prefills=False):
        if self.fail:
            raise RuntimeError("scheduler failure")
        return throttle_prefills, self.prefill_capacity_bound, self.max_num_scheduled_tokens

def worker(balanced=False):
    spec=spec_from_file_location("guard", Path(__file__).resolve().parents[3]/"src/latency.py")
    if not Path(spec.origin).is_file():
        from importlib.util import find_spec
        spec=spec_from_file_location("guard", find_spec("infer_turbo.latency").origin)
    guard=module_from_spec(spec)
    with patch.dict(sys.modules, {"vllm.v1.core.sched.async_scheduler": NS(AsyncScheduler=Stub)}):
        spec.loader.exec_module(guard)
    return guard.BalancedScheduler() if balanced else guard.LatencyScheduler()

class TestGuard(unittest.TestCase):
    def setUp(self):
        self.s=worker()
        self.s.running=[NS(is_prefill_chunk=False,num_output_tokens=1)]
        self.prompt=NS(num_prompt_tokens=20480)
        self.normal=False,True,32768

    def test_decode_only(self):
        self.assertEqual(self.s.schedule(),self.normal)

    def test_short_mixed(self):
        self.s.waiting.append(NS(num_prompt_tokens=800))
        self.assertEqual(self.s.schedule(),self.normal)

    def test_fairness(self):
        self.s.waiting.append(self.prompt)
        for _ in range(4):
            self.assertEqual(self.s.schedule(),(True,False,32768))
            self.assertTrue(self.s.prefill_capacity_bound)
        self.assertEqual(self.s.schedule(), self.normal)
        self.s.running[0].num_output_tokens=12
        self.assertEqual(self.s.schedule(), self.normal)

    def test_balanced(self):
        s=worker(balanced=True)
        s.waiting.append(self.prompt)
        s.running=self.s.running
        self.assertEqual([s.schedule()[0] for _ in range(3)], [True,True,False])
        s.running[0].num_output_tokens=6
        self.assertEqual(s.schedule(),self.normal)

    def test_continuation(self):
        self.s.running.append(NS(is_prefill_chunk=True))
        self.assertEqual(self.s.schedule(), (True,False,32768))
        self.s.running.pop(0)
        self.assertEqual(self.s.schedule(), self.normal)

    def test_capacity(self):
        self.s.running[0].num_output_tokens=275
        self.s.waiting.extend([self.prompt]*2)
        self.assertEqual(self.s.schedule(),(False,True,20486))
        self.assertEqual(self.s.max_num_scheduled_tokens,32768)
        self.prompt.num_prompt_tokens=42000
        self.assertEqual(self.s.schedule(),self.normal)

    def test_no_decode(self):
        self.s.running.clear()
        self.s.skipped_waiting.append(self.prompt)
        self.assertEqual(self.s.schedule(),self.normal)

    def test_no_policy_override(self):
        self.s.waiting.append(self.prompt)
        self.assertEqual(self.s.schedule(True), (True,True,32768))
        for name in ("data_parallel_size","pipeline_parallel_size"):
            setattr(self.s.parallel_config,name,2)
            self.assertEqual(self.s.schedule(),self.normal)
            setattr(self.s.parallel_config,name,1)

    def test_exception_safety(self):
        self.s.waiting.extend([self.prompt]*2)
        self.s.fail=True
        for count in (1,20):
            self.s.running[0].num_output_tokens=count
            with self.assertRaises(RuntimeError):self.s.schedule()
            self.assertTrue(self.s.prefill_capacity_bound)
            self.assertEqual(self.s.max_num_scheduled_tokens,32768)

if __name__ == "__main__":
    unittest.main()
