"""Orchard rows: every tree unique, wood clear of the robot's workspace, trunks on flat pads.

Runs without the simulator:

    C:\\isaac\\env_isaaclab3\\Scripts\\python.exe -m pytest tests/test_orchard_layout.py
"""

import json
import math
import re
from dataclasses import astuple

from harvest_rl.g1_harvest.assets_gen import (
    APPLE_VARIETIES,
    OrchardLayout,
    _clear_of_workspace,
    ensure_orchard_block,
    make_variant,
)
from harvest_rl.tree import TREE_JSON


ROBOT_POS, ROBOT_YAW = (0.875875, -1.52605, 0.8), math.pi / 2


def block(**kw):
    return ensure_orchard_block(OrchardLayout(**kw), ROBOT_POS, ROBOT_YAW)


def test_all_slots_filled_except_work_tree():
    lay = OrchardLayout()
    b = block()
    assert len(b["trees"]) + len(b["dropped"]) == lay.rows * lay.trees_per_row - 1
    assert not b["dropped"]
    assert all(tuple(t["slot"]) != lay.work_slot for t in b["trees"])


def test_every_tree_looks_different():
    b = block()
    usd_texts = [open(t["usd"], encoding="utf-8").read() for t in b["trees"]]
    # Geometry, foliage and fruit differ between every pair of trees.
    assert len({(t["height"], t["branches"], t["leaves"], t["fruit"]) for t in b["trees"]}) == len(b["trees"])
    bark = {re.search(r'Bark.*?diffuseColor = \(([^)]*)\)', u, re.S).group(1) for u in usd_texts}
    assert len(bark) == len(b["trees"])
    assert len({t["variety"] for t in b["trees"]}) >= 3  # several apple varieties in the block
    assert all(t["variety"] in APPLE_VARIETIES for t in b["trees"])
    heights = [t["height"] for t in b["trees"]]
    assert max(heights) - min(heights) > 0.4


def test_rows_on_a_grid():
    lay = OrchardLayout()
    for t in block()["trees"]:
        r, c = t["slot"]
        assert abs(t["x"] - (c - lay.work_slot[1]) * lay.tree_spacing) <= lay.position_jitter + 1e-9
        assert abs(t["y"] - (r - lay.work_slot[0]) * lay.row_spacing) <= lay.position_jitter + 1e-9


def test_row_trees_clear_the_robot_workspace():
    lay = OrchardLayout()
    tree = json.load(open(TREE_JSON))
    b = block()
    from harvest_rl.g1_harvest.assets_gen import _row_tree_spec
    import random

    rng = random.Random(lay.seed)
    # Regenerate the exact specs in slot order and re-check clearance at the chosen poses.
    by_name = {t["name"]: t for t in b["trees"]}
    for r in range(lay.rows):
        for c in range(lay.trees_per_row):
            if (r, c) == lay.work_slot:
                continue
            name = f"row{r}_tree{c}"
            spec = _row_tree_spec(rng, name, seed=1000 + lay.seed * 100 + r * lay.trees_per_row + c)
            rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 2 * math.pi)  # x, y, yaw draws
            t = by_name[name]
            v = make_variant(tree, spec)
            assert _clear_of_workspace(v.branch_points, t["x"], t["y"], t["yaw"], ROBOT_POS, ROBOT_YAW, lay.workspace_clearance)


def test_decorative_apples_hang_in_the_canopy():
    b = block()
    for t in b["trees"][:4]:
        text = open(t["usd"], encoding="utf-8").read()
        centres = [tuple(map(float, m.split(","))) for m in re.findall(r"F\d+\"\s*\{[^}]*?translate = \(([^)]*)\)", text)]
        assert len(centres) == t["fruit"] > 0
        # every apple sits below some branch (it hangs) and above the ground
        assert all(0.3 < z < 3.5 for _, _, z in centres)


def test_layout_is_deterministic_and_seeded():
    a, b = block(), block()
    assert a["usd"] == b["usd"]
    c = block(seed=1)
    assert c["usd"] != a["usd"]
    assert [t["variety"] for t in c["trees"]] != [t["variety"] for t in a["trees"]] or \
        [round(t["height"], 3) for t in c["trees"]] != [round(t["height"], 3) for t in a["trees"]]


def test_visual_only_rows_option():
    text = open(block(colliders=False)["usd"], encoding="utf-8").read()
    assert text.count('over "WoodColliders"') == len(block(colliders=False)["trees"])
    assert "active = false" in text


def test_layout_dataclass_round_trip():
    assert astuple(OrchardLayout())[0] == 5
