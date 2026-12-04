"""Compatibility entrypoint: truthful phase-two loop/lease regression tests."""
from test_agent_phase2 import LoopTests, LeaseTests
if __name__ == '__main__':
    import unittest
    unittest.main(verbosity=2)
