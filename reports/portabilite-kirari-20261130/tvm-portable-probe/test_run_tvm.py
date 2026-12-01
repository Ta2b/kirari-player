import unittest

from run_tvm import guard_metrics


class TestGuard(unittest.TestCase):
    def test_relative_guard(self):
        base={'max_abs':0.02,'rmse':0.002,'p99_abs':0.005}
        good={'finite':True,'max_abs':0.021,'rmse':0.0021,'p99_abs':0.0052}
        self.assertTrue(guard_metrics(good,base))
        self.assertFalse(guard_metrics({**good,'p99_abs':0.006},base))
        self.assertFalse(guard_metrics({**good,'finite':False},base))


if __name__=='__main__':unittest.main()
