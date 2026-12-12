"""Exercise the TTT-compatible sandbox behavior in real subprocesses."""

import unittest

from evaluation.sandbox import run_code


class TTTSandboxCompatibilityTests(unittest.TestCase):
    def test_spawned_worker_reenters_search_before_running_its_job(self):
        code = '''from concurrent.futures import ProcessPoolExecutor

entry_calls = 0

def job():
    return [entry_calls]

def run():
    global entry_calls
    entry_calls += 1
    print("search-entry", flush=True)
    with ProcessPoolExecutor(max_workers=1) as pool:
        result = pool.submit(job).result()
    print("search-finished", flush=True)
    return result
'''
        for feedback in (False, True):
            with self.subTest(stdout_feedback=feedback):
                result = run_code(code, "run", 10, max_cpus=1,
                                  stdout_feedback=feedback)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["value"], [1])
                self.assertTrue(result["stdout"].startswith("search-entry"), result)
                self.assertTrue(result["stdout"].rstrip().endswith("search-finished"), result)

    def test_repeated_shared_memory_unlink_succeeds(self):
        code = '''from multiprocessing.shared_memory import SharedMemory

def run():
    block = SharedMemory(create=True, size=1)
    try:
        block.buf[0] = 7
        value = int(block.buf[0])
        block.unlink()
        block.unlink()
        return [value]
    finally:
        block.close()
'''
        result = run_code(code, "run", 10, stdout_feedback=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["value"], [7])


if __name__ == "__main__":
    unittest.main()
