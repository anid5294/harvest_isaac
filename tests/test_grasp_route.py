"""Standard-library checks for validation of a preselected grasp route."""
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest


ROOT = Path(__file__).resolve().parents[1] / "harvest_rl/harvest_rl"
PACKAGE = types.ModuleType("_grasp_route_test")
PACKAGE.__path__ = [str(ROOT)]
sys.modules[PACKAGE.__name__] = PACKAGE


def load_module(name):
    spec = importlib.util.spec_from_file_location(
        f"{PACKAGE.__name__}.{name}", ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CORRIDOR = load_module("extraction_corridor")
ROUTE = load_module("grasp_route")


class GraspRouteTests(unittest.TestCase):
    def test_exact_segment_distance_interior_parallel_and_point(self):
        self.assertAlmostEqual(ROUTE.segment_distance((-1,0,0),(1,0,0),
            (0,-1,.004),(0,1,.004)),.004)
        self.assertAlmostEqual(ROUTE.segment_distance((0,0,0),(1,0,0),
            (.2,.01,0),(.8,.01,0)),.01)
        self.assertAlmostEqual(ROUTE.segment_distance((0,0,0),(0,0,0),
            (1,-1,0),(1,1,0)),1.)
    def setUp(self):
        self.start = (.30, 0., 0.)
        self.basket = (.45, .15, 0.)
        self.root = (0., 0., 0.)
        self.branch = dict(start=(.30, -.08, .09), end=(.30, .08, .09),
                           radius_start=.012, radius_end=.012)

    def test_accepts_route_selected_by_corridor_planner(self):
        planned = CORRIDOR.select_corridor(
            self.start, self.basket, self.root, [self.branch], .025, .18)
        result = ROUTE.validate_grasp_route(
            self.start, self.basket, self.root, [self.branch], .025,
            planned, (0., 0., 0.))
        self.assertTrue(result["valid"], result)
        self.assertGreaterEqual(result["clearance_m"], .003)

    def test_rejects_reach_violation_without_route_search(self):
        corridor = CORRIDOR.select_corridor(
            self.start, self.basket, self.root, [], .025, .18)
        result = ROUTE.validate_grasp_route(
            self.start, self.basket, (3., 0., 0.), [], .025, corridor, (0., 0., 0.))
        self.assertFalse(result['valid'])
        self.assertEqual(result['reason'], 'reach')

    def test_rejects_start_deflection_toward_branch_without_changing_route(self):
        corridor = CORRIDOR.select_corridor(
            self.start, self.basket, self.root, [], .025, .18)
        nearby = dict(start=(.30, -.02, .033), end=(.30, .02, .033),
                      radius_start=.002, radius_end=.002)
        original = ROUTE.validate_grasp_route(
            self.start, self.basket, self.root, [nearby], .025,
            corridor, (0., 0., 0.))
        self.assertTrue(original["valid"], original)

        deflected_start = (self.start[0], self.start[1], self.start[2] + .004)
        deflected = ROUTE.validate_grasp_route(
            deflected_start, self.basket, self.root, [nearby], .025,
            corridor, (0., 0., 0.))
        self.assertEqual(corridor, CORRIDOR.select_corridor(
            self.start, self.basket, self.root, [], .025, .18))
        self.assertFalse(deflected["valid"])
        self.assertEqual(deflected["reason"], "fruit_clearance")

    def test_translation_and_yaw_equivariance(self):
        corridor = CORRIDOR.select_corridor(
            self.start, self.basket, self.root, [self.branch], .025, .18)
        baseline = ROUTE.validate_grasp_route(
            self.start, self.basket, self.root, [self.branch], .025,
            corridor, (.01, -.02, .03))
        angle = .73

        def transform(point):
            x, y, z = point
            return (math.cos(angle)*x - math.sin(angle)*y + 1.2,
                    math.sin(angle)*x + math.cos(angle)*y - .4, z + .8)

        moved_branch = dict(
            self.branch, start=transform(self.branch["start"]),
            end=transform(self.branch["end"]))
        moved_corridor = {
            **corridor,
            "extraction_goal": transform(corridor["extraction_goal"]),
            "lift_goal": transform(corridor["lift_goal"]),
        }
        x, y, z = .01, -.02, .03
        moved_offset = (math.cos(angle)*x - math.sin(angle)*y,
                       math.sin(angle)*x + math.cos(angle)*y, z)
        moved = ROUTE.validate_grasp_route(
            transform(self.start), transform(self.basket), transform(self.root),
            [moved_branch], .025, moved_corridor, moved_offset)
        self.assertEqual(moved["valid"], baseline["valid"])
        for key in ("clearance_m", "palm_clearance_m"):
            self.assertAlmostEqual(moved[key], baseline[key], places=11)

    def test_invalid_inputs_raise_value_error(self):
        corridor = CORRIDOR.select_corridor(
            self.start, self.basket, self.root, [], .025, .18)
        args = (self.start, self.basket, self.root, [], .025, corridor, (0., 0., 0.))
        with self.assertRaises(ValueError):
            ROUTE.validate_grasp_route(*args[:4], float("nan"), *args[5:])
        with self.assertRaises(ValueError):
            ROUTE.validate_grasp_route(*args, sample_step=.006)
        with self.assertRaises(ValueError):
            ROUTE.validate_grasp_route((.3, 0.), *args[1:])

        invalid_branch = dict(start=(.3, 0., .2), end=(.3, .1, .2),
                              radius_start=float("nan"), radius_end=.01)
        with self.assertRaises(ValueError):
            ROUTE.validate_grasp_route(
                self.start, self.basket, self.root, [invalid_branch], .025,
                corridor, (0., 0., 0.))


if __name__ == "__main__":
    unittest.main()
