"""Offline checks for the Isaac Lab 2/3 boundary (no simulator required)."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class FakeTensor:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        if isinstance(key, tuple) and key[0] is Ellipsis:
            columns = key[1]
            return FakeTensor([row[columns] if isinstance(columns, slice) else [row[i] for i in columns]
                               for row in self.rows])
        return self.rows[key]


class CompatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "harvest_rl" / "compat.py"
        spec = importlib.util.spec_from_file_location("harvest_rl_compat_test", source)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"torch": types.SimpleNamespace(Tensor=FakeTensor)}):
            spec.loader.exec_module(module)
        cls.compat = module

    def test_old_root_pose_uses_first_seven_values_of_default_state(self):
        self.compat.LAB3 = False
        state = FakeTensor([[1, 2, 3, 1, 0, 0, 0, 4, 5, 6, 7, 8, 9]])
        pose = self.compat.default_root_pose(types.SimpleNamespace(default_root_state=state))
        self.assertEqual(pose.rows, [[1, 2, 3, 1, 0, 0, 0]])

    def test_new_root_pose_unwraps_tensor(self):
        self.compat.LAB3 = True
        pose = FakeTensor([[1, 2, 3, 0, 0, 0, 1]])
        data = types.SimpleNamespace(default_root_pose=types.SimpleNamespace(torch=pose))
        self.assertIs(self.compat.default_root_pose(data), pose)

    def test_quaternion_order_and_asset_writer_dispatch(self):
        self.compat.LAB3 = False
        self.assertEqual(self.compat.backend_quat_xyzw((2, 3, 4, 1)), (1, 2, 3, 4))
        self.assertEqual(self.compat.canonical_quat(FakeTensor([[1, 2, 3, 4]])).rows, [[2, 3, 4, 1]])
        calls = []
        asset = types.SimpleNamespace(
            write_root_pose_to_sim=lambda **kw: calls.append(("old", kw)),
            write_root_pose_to_sim_index=lambda **kw: calls.append(("new", kw)),
        )
        self.compat.asset_call(asset, "write_root_pose_to_sim", root_pose=7)
        self.compat.LAB3 = True
        self.compat.asset_call(asset, "write_root_pose_to_sim", root_pose=8)
        self.assertEqual(calls, [("old", {"root_pose": 7}), ("new", {"root_pose": 8})])


if __name__ == "__main__":
    unittest.main()
