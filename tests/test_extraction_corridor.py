"""Simulator-free corridor geometry regression tests."""
import importlib.util
import math
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "harvest_rl/harvest_rl/extraction_corridor.py"
SPEC = importlib.util.spec_from_file_location("extraction_corridor", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
select_corridor = MODULE.select_corridor


class CorridorTests(unittest.TestCase):
    def setUp(self):
        self.start = (.30, 0., .0)
        self.basket = (.45, .15, .0)
        self.root = (0., 0., 0.)
        self.branch = dict(start=(.30, -.08, .09), end=(.30, .08, .09),
                           radius_start=.012, radius_end=.012)

    def plan(self, branches, **kwargs):
        return select_corridor(self.start, self.basket, self.root, branches, .025, .18, **kwargs)

    def test_empty_branches_deterministic_and_bounded(self):
        result = self.plan([])
        self.assertEqual(result, self.plan([]))
        self.assertEqual(result["candidates_evaluated"], 64)
        self.assertEqual(result["clearance_m"], math.inf)

    def test_obstacle_blocks_vertical_but_extraction_is_clear(self):
        self.assertLess(MODULE._distance((.30, 0., .09), self.branch["start"], self.branch["end"])-.037, 0)
        result = self.plan([self.branch])
        self.assertGreaterEqual(result["clearance_m"], .003)
        self.assertGreater(math.dist(result["extraction_goal"], self.start), .13)
        self.assertEqual(result["lift_goal"][2], .18)

    def test_start_collision_fails_closed(self):
        branch = dict(self.branch, start=self.start, end=self.start)
        with self.assertRaises(ValueError):
            self.plan([branch])

    def test_reach_failure(self):
        with self.assertRaises(ValueError):
            select_corridor(self.start, self.basket, (3., 0., 0.), [], .025, .18)

    def test_initial_palm_overlap_can_escape(self):
        branch = dict(start=(.30, .10, 0.), end=(.30, .10, 0.),
                      radius_start=.01, radius_end=.01)
        result = self.plan([branch], palm_offset=(0., .10, 0.))
        self.assertGreaterEqual(result["clearance_m"], .003)
        self.assertAlmostEqual(result["palm_clearance_m"], -.055)

    def test_reach_inner_sphere_between_endpoints(self):
        self.assertLess(MODULE._distance((0., 0., 0.), (.3, 0., 0.), (-.3, 0., 0.)), .20)
        with self.assertRaises(ValueError):
            select_corridor((.3, 0., 0.), (-.3, 0., 0.), (0., 0., 0.), [], .025, 0.)

    def test_translation_and_yaw_equivariance(self):
        original = self.plan([self.branch])
        angle = .73
        def transform(p):
            return (math.cos(angle)*p[0]-math.sin(angle)*p[1]+1.2,
                    math.sin(angle)*p[0]+math.cos(angle)*p[1]-.4, p[2]+.8)
        branch = dict(self.branch, start=transform(self.branch["start"]), end=transform(self.branch["end"]))
        moved = select_corridor(transform(self.start), transform(self.basket), transform(self.root),
                                [branch], .025, .98)
        for key in ("extraction_goal", "lift_goal"):
            for x, y in zip(transform(original[key]), moved[key]):
                self.assertAlmostEqual(x, y, places=11)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            select_corridor(self.start, self.basket, self.root, [], float("nan"), .18)


if __name__ == "__main__":
    unittest.main()
