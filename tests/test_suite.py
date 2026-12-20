import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "examples"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "suite"))

from holds import Verdict, check
from tasks import TASKS


class TestSuite(unittest.TestCase):
    def test_twenty_tasks_with_unique_names(self):
        self.assertEqual(len(TASKS), 20)
        self.assertEqual(len({t.name for t in TASKS}), 20)

    def test_reference_implementations_pass(self):
        for task in TASKS:
            with self.subTest(task=task.name):
                report = check(task.reference, task.generators,
                               cases=task.cases, seed=task.seed,
                               contract=task.contract)
                self.assertEqual(report.verdict, Verdict.TESTED,
                                 report.summary())

    def test_every_seeded_fault_is_caught(self):
        for task in TASKS:
            for fault_name, fn in task.faults.items():
                with self.subTest(task=task.name, fault=fault_name):
                    report = check(fn, task.generators,
                                   cases=task.cases, seed=task.seed,
                                   contract=task.contract)
                    self.assertEqual(report.verdict, Verdict.FAILED,
                                     report.summary())
                    self.assertIsNotNone(report.counterexample)


if __name__ == "__main__":
    unittest.main()
