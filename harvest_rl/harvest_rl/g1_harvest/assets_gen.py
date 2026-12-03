"""Generated USD assets for the G1 harvesting benchmark (pure Python, no simulator needed).

Everything here is deterministic and written as plain-text USDA into
``harvest_rl/assets/generated/`` the first time it is needed (or with
``scripts/build_g1_harvest_assets.py``):

* **Tree library** (:func:`ensure_tree_library`): variants of the OrchardBench seed-42 tree
  (``tree.json``) with different heights, canopy spreads, mirrored branch arrangements and
  pruned laterals. Each variant is a *kinematic* rigid body (so it can be re-posed at reset)
  with one convex-hull collider per branch, a merged visual wood mesh and merged visual
  leaves, and no apples (the physical apples are spawned by the env). Each variant also gets
  a list of **apple sites**: stem anchors on the underside of thin branches where a hanging
  apple of the largest size clears all wood, spaced so that no two apples overlap.
* **Apple sizes** (:func:`ensure_apple_sizes`): the YCB apple scaled about its centre.
* **G1 with a torso-mounted basket** (:func:`ensure_robot_with_basket`): harvest_rl's G1 USD
  referenced unchanged, plus a ``basket_link`` rigid body (floor + 4 walls) welded to
  ``torso_link`` with a fixed joint inside the articulation. The basket therefore moves with
  the torso under any motion, its mass is part of the robot, and its pose comes from the
  robot's own kinematics.

Each generated prim root carries ``custom`` attributes (``harvest:tree_variant``,
``harvest:apple_scale``) so the env can read back which prototype each env received.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..tree import APPLE_DIR, APPLE_USD, ASSET_DIR, TREE_JSON

GENERATED_DIR = ASSET_DIR / "generated"
GENERATOR_VERSION = 6

APPLE_HALF_EXTENTS = tuple(json.loads((APPLE_DIR / "half_extents.json").read_text())["half_extents_m"])
STEM_LENGTH = 0.025
"""Exposed stem length [m] (tree.json)."""

# ---------------------------------------------------------------------------------------
# Small vector helpers
# ---------------------------------------------------------------------------------------


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def _mul(a, s):
    return [x * s for x in a]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    return _mul(a, 1.0 / n) if n > 1e-12 else [0.0, 0.0, 1.0]


def _quat_rotate(q, v):
    """Rotate v by quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    u = [x, y, z]
    t = _mul(_cross(u, v), 2.0)
    return _add(_add(v, _mul(t, w)), _cross(u, t))


def segment_distance(p, a, b):
    """Distance from point p to segment ab, and the segment parameter."""
    d = _sub(b, a)
    dd = _dot(d, d)
    t = 0.0 if dd < 1e-12 else max(0.0, min(1.0, _dot(_sub(p, a), d) / dd))
    return _norm(_sub(p, _add(a, _mul(d, t)))), t


def _fmt(v):
    return "(" + ", ".join(f"{c:.6g}" for c in v) + ")"


def _fmt_list(vs):
    return "[" + ", ".join(_fmt(v) for v in vs) + "]"


# ---------------------------------------------------------------------------------------
# Tree variants
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TreeVariantSpec:
    name: str
    seed: int
    height_scale: float = 1.0
    """Scale of all heights (z) about the ground."""
    canopy_scale: float = 1.0
    """Scale of the horizontal spread (x, y) about the trunk."""
    prune_fraction: float = 0.0
    """Fraction of lateral shoots (order >= 3 chains) removed together with their sub-branches."""
    mirror: bool = False
    """Mirror the branch arrangement (x -> -x)."""
    split: str = "train"
    """``"train"`` or ``"heldout"`` (never seen in training; stage-6 evaluation)."""
    # -- appearance (visual only; physics is unaffected)
    bark_color: tuple[float, float, float] = (0.26, 0.13, 0.055)
    leaf_color: tuple[float, float, float] = (0.12, 0.32, 0.05)
    leaf_color_jitter: float = 0.15
    """Per-leaf relative brightness/hue jitter, so a canopy is not one flat green."""
    leaf_keep: float = 1.0
    """Fraction of leaves kept (canopy density)."""
    leaf_scale: float = 1.0
    leaf_multiplier: int = 2
    """Leaf blades per source leaf: extra blades are scattered (+-6 cm, random tilt) around
    each original one, filling out the sparse OrchardBench canopy."""
    fruit_count: int = 0
    """Decorative (visual-only) apples; 0 for the work trees, whose apples are physical."""
    fruit_colors: tuple[tuple[float, float, float], ...] = ((0.75, 0.08, 0.06),)
    fruit_scale: float = 1.0


TREE_LIBRARY: tuple[TreeVariantSpec, ...] = (
    TreeVariantSpec("seed42", seed=0),
    TreeVariantSpec("tall_narrow", seed=1, height_scale=1.12, canopy_scale=0.90, prune_fraction=0.10,
                    bark_color=(0.30, 0.17, 0.08), leaf_color=(0.16, 0.36, 0.06), leaf_scale=0.9),
    TreeVariantSpec("short_wide_mirror", seed=2, height_scale=0.90, canopy_scale=1.15, prune_fraction=0.10, mirror=True,
                    bark_color=(0.22, 0.12, 0.06), leaf_color=(0.09, 0.27, 0.05), leaf_scale=1.15),
    TreeVariantSpec("pruned_mirror", seed=3, prune_fraction=0.30, mirror=True,
                    bark_color=(0.33, 0.20, 0.11), leaf_color=(0.20, 0.38, 0.08), leaf_keep=0.8),
    TreeVariantSpec("wide_dense", seed=4, height_scale=1.05, canopy_scale=1.08,
                    bark_color=(0.24, 0.15, 0.09), leaf_color=(0.10, 0.30, 0.07), leaf_scale=1.2),
    TreeVariantSpec("compact_mirror", seed=5, height_scale=0.94, canopy_scale=0.94, prune_fraction=0.18, mirror=True,
                    bark_color=(0.28, 0.14, 0.05), leaf_color=(0.18, 0.34, 0.04), leaf_keep=0.85),
    TreeVariantSpec("heldout_tall_sparse", seed=11, height_scale=1.15, canopy_scale=1.10, prune_fraction=0.28, mirror=True,
                    split="heldout", bark_color=(0.35, 0.22, 0.12), leaf_color=(0.22, 0.40, 0.10), leaf_keep=0.7),
    TreeVariantSpec("heldout_low_dense", seed=12, height_scale=0.88, canopy_scale=0.92, prune_fraction=0.05,
                    split="heldout", bark_color=(0.20, 0.11, 0.05), leaf_color=(0.08, 0.25, 0.04), leaf_scale=1.25),
)
"""The tree library, ordered so that stage configs can grow variety by taking a longer prefix."""


@dataclass
class TreeVariant:
    spec: TreeVariantSpec
    branches: list[dict]
    leaves: list[dict]
    sites: list[list[float]] = field(default_factory=list)
    """Apple stem anchors (x, y, z) in the tree's frame [m]."""
    branch_points: list[list[float]] = field(default_factory=list)
    """Points along every branch (x, y, z, radius) for clearance checks [m]."""


def _transform_point(p, spec: TreeVariantSpec):
    x, y, z = p
    if spec.mirror:
        x = -x
    return [x * spec.canopy_scale, y * spec.canopy_scale, z * spec.height_scale]


def make_variant(tree: dict, spec: TreeVariantSpec) -> TreeVariant:
    rng = random.Random(spec.seed)
    branches = {int(b["id"]): b for b in tree["branches"]}
    children: dict[int, list[int]] = {}
    for b in branches.values():
        children.setdefault(int(b["parent_id"]), []).append(int(b["id"]))
    removed: set[int] = set()
    # Lateral shoots: a branch chain of order >= 3 cut at its base (where the order steps up).
    # The leader and scaffold limbs (order <= 2) are never pruned.
    laterals = sorted(
        i for i, b in branches.items()
        if int(b["order"]) >= 3 and int(branches.get(int(b["parent_id"]), b)["order"]) < int(b["order"])
    )
    for i in rng.sample(laterals, int(round(spec.prune_fraction * len(laterals)))):
        stack = [i]
        while stack:
            j = stack.pop()
            if j not in removed:
                removed.add(j)
                stack.extend(children.get(j, []))
    out_branches = []
    for i, b in sorted(branches.items()):
        if i in removed:
            continue
        out_branches.append({
            "id": i, "parent_id": int(b["parent_id"]), "order": int(b["order"]),
            "start": _transform_point(b["start"], spec), "end": _transform_point(b["end"], spec),
            "radius_start": float(b["radius_start"]), "radius_end": float(b["radius_end"]),
        })
    out_leaves = []
    leaf_rng = random.Random(spec.seed * 7919 + 1)
    for leaf in tree.get("leaves", []):
        if int(leaf["parent_branch_id"]) in removed or leaf_rng.random() > spec.leaf_keep:
            continue
        # Leaf blade as a diamond in the source frame, then transformed like the wood.
        q = leaf["orientation_xyzw"]
        base = leaf["position"]
        along = _quat_rotate(q, [0.0, 0.0, 1.0])
        side = _quat_rotate(q, [1.0, 0.0, 0.0])
        length, width = float(leaf["length"]) * spec.leaf_scale, float(leaf["width"]) * spec.leaf_scale
        for k in range(max(1, spec.leaf_multiplier)):
            b, a, sd = base, along, side
            if k > 0:  # a scattered copy: nearby base, tilted blade
                b = _add(base, [leaf_rng.uniform(-0.06, 0.06) for _ in range(3)])
                a = _unit(_add(along, [leaf_rng.uniform(-0.7, 0.7) for _ in range(3)]))
                sd = _unit(_cross(a, _unit([leaf_rng.uniform(-1, 1) for _ in range(3)])))
            mid = _add(b, _mul(a, 0.45 * length))
            pts = [b, _add(mid, _mul(sd, 0.5 * width)), _add(b, _mul(a, length)), _sub(mid, _mul(sd, 0.5 * width))]
            out_leaves.append({"points": [_transform_point(q, spec) for q in pts], "class": int(leaf.get("mesh_class", 0))})
    v = TreeVariant(spec, out_branches, out_leaves)
    v.branch_points = _branch_points(out_branches)
    v.sites = _apple_sites(out_branches, rng)
    return v


def _branch_points(branches, step=0.05):
    pts = []
    for b in branches:
        length = _norm(_sub(b["end"], b["start"]))
        n = max(2, int(math.ceil(length / step)) + 1)
        for k in range(n):
            t = k / (n - 1)
            p = _add(b["start"], _mul(_sub(b["end"], b["start"]), t))
            pts.append(p + [b["radius_start"] + t * (b["radius_end"] - b["radius_start"])])
    return pts


MAX_APPLE_SCALE = 1.15
"""Largest apple scale the sites must fit (see ``G1HarvestEnvCfg.apple_scales``)."""


def apple_clearance_radius() -> float:
    return max(APPLE_HALF_EXTENTS) * MAX_APPLE_SCALE


def hanging_center(anchor, scale=MAX_APPLE_SCALE):
    """Centre of an apple of ``scale`` hanging straight down from ``anchor``."""
    return [anchor[0], anchor[1], anchor[2] - STEM_LENGTH - APPLE_HALF_EXTENTS[2] * scale]


def _apple_sites(branches, rng, clearance_margin=0.008, min_height=0.55, max_height=2.3):
    """Stem anchors under thin branches where the largest apple hangs clear of all wood."""
    r_apple = apple_clearance_radius()
    candidates = []
    for b in branches:
        if b["order"] < 1 or b["radius_end"] > 0.03:
            continue
        d = _sub(b["end"], b["start"])
        if _norm(d) < 0.06:
            continue
        for t in (0.25, 0.45, 0.65, 0.85):
            t = min(0.95, max(0.05, t + rng.uniform(-0.08, 0.08)))
            p = _add(b["start"], _mul(d, t))
            r = b["radius_start"] + t * (b["radius_end"] - b["radius_start"])
            anchor = [p[0], p[1], p[2] - r]
            if not (min_height < anchor[2] < max_height):
                continue
            c = hanging_center(anchor)
            stem_mid = [anchor[0], anchor[1], anchor[2] - 0.5 * STEM_LENGTH]
            ok = True
            for o in branches:
                dist, _ = segment_distance(c, o["start"], o["end"])
                if dist - max(o["radius_start"], o["radius_end"]) < r_apple + clearance_margin:
                    ok = False
                    break
                if o is not b:
                    dist, _ = segment_distance(stem_mid, o["start"], o["end"])
                    if dist - max(o["radius_start"], o["radius_end"]) < 0.004:
                        ok = False
                        break
            if ok:
                candidates.append(anchor)
    rng.shuffle(candidates)
    sites = []
    min_gap = 2.0 * r_apple + 0.01
    for a in candidates:
        if all(_norm(_sub(a, s)) > min_gap for s in sites):
            sites.append(a)
    return sites


# ---------------------------------------------------------------------------------------
# USDA writers
# ---------------------------------------------------------------------------------------


def _frustum(start, end, r0, r1, sides):
    axis = _unit(_sub(end, start))
    ref = [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0]
    u = _unit(_cross(axis, ref))
    w = _cross(axis, u)
    pts = []
    for c, r in ((start, r0), (end, r1)):
        for k in range(sides):
            a = 2.0 * math.pi * k / sides
            pts.append(_add(c, _add(_mul(u, r * math.cos(a)), _mul(w, r * math.sin(a)))))
    faces = []
    for k in range(sides):
        k1 = (k + 1) % sides
        faces += [k, k1, sides + k1, k, sides + k1, sides + k]
    for k in range(1, sides - 1):  # caps
        faces += [0, k + 1, k, sides, sides + k, sides + k + 1]
    return pts, faces


_MATERIALS = '''    def "Materials"
    {{
        def Material "Bark"
        {{
            token outputs:surface.connect = </Tree/Materials/Bark/Surface.outputs:surface>
            def Shader "Surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = {bark}
                float inputs:roughness = 0.85
                token outputs:surface
            }}
        }}
        def Material "Leaf"
        {{
            token outputs:surface.connect = </Tree/Materials/Leaf/Surface.outputs:surface>
            def Shader "Surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = {leaf}
                float inputs:roughness = 0.8
                token outputs:surface
            }}
        }}
    }}
'''


def _jitter_color(rng, color, amount):
    """Random brightness and a small yellow/blue shift of an RGB colour."""
    b = 1.0 + rng.uniform(-amount, amount)
    h = rng.uniform(-0.5 * amount, 0.5 * amount)
    r, g, bl = color
    return tuple(max(0.0, min(1.0, c)) for c in (r * b * (1 + h), g * b, bl * b * (1 - h)))


def write_tree_usda(variant: TreeVariant, index: int, path: Path, kinematic: bool = True) -> None:
    """Write one tree. ``kinematic``: a kinematic rigid body that the env re-poses (work trees);
    otherwise its colliders are static (orchard-row trees)."""
    spec = variant.spec
    rng = random.Random(spec.seed * 104729 + 17)
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "Tree"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "Tree" (',
        *(['    prepend apiSchemas = ["PhysicsRigidBodyAPI"]'] if kinematic else []),
        ")",
        "{",
        *(["    bool physics:kinematicEnabled = 1"] if kinematic else []),
        f"    custom int harvest:tree_variant = {index}",
        f'    custom string harvest:tree_name = "{spec.name}"',
        _MATERIALS.format(bark=_fmt(spec.bark_color), leaf=_fmt(spec.leaf_color)),
    ]
    # Visual wood: one merged smooth mesh.
    pts, idx = [], []
    for b in variant.branches:
        p, f = _frustum(b["start"], b["end"], b["radius_start"], b["radius_end"], 10)
        idx += [i + len(pts) for i in f]
        pts += p
    lines += [
        '    def Mesh "WoodVisual" (',
        '        prepend apiSchemas = ["MaterialBindingAPI"]',
        "    )",
        "    {",
        "        uniform bool doubleSided = 1",
        f"        int[] faceVertexCounts = [{', '.join(['3'] * (len(idx) // 3))}]",
        f"        int[] faceVertexIndices = [{', '.join(map(str, idx))}]",
        f"        point3f[] points = {_fmt_list(pts)}",
        "        rel material:binding = </Tree/Materials/Bark>",
        '        uniform token subdivisionScheme = "none"',
        "    }",
    ]
    # Leaves: one merged visual mesh, no collision, a slightly different green per leaf
    # (per-face displayColor; no material is bound, so the renderer uses these colours).
    pts, idx, colors = [], [], []
    for leaf in variant.leaves:
        n = len(pts)
        pts += leaf["points"]
        idx += [n, n + 1, n + 2, n, n + 2, n + 3]
        c = _jitter_color(rng, spec.leaf_color, spec.leaf_color_jitter)
        colors += [c, c]
    if pts:
        lines += [
            '    def Mesh "Leaves"',
            "    {",
            "        uniform bool doubleSided = 1",
            f"        int[] faceVertexCounts = [{', '.join(['3'] * (len(idx) // 3))}]",
            f"        int[] faceVertexIndices = [{', '.join(map(str, idx))}]",
            f"        point3f[] points = {_fmt_list(pts)}",
            f"        color3f[] primvars:displayColor = {_fmt_list(colors)} (",
            '            interpolation = "uniform"',
            "        )",
            '        uniform token subdivisionScheme = "none"',
            "    }",
        ]
    # Decorative apples (visual only) hanging from this tree's own stem sites.
    if spec.fruit_count > 0 and variant.sites:
        chosen = rng.sample(variant.sites, min(spec.fruit_count, len(variant.sites)))
        lines += ['    def Scope "Fruit"', "    {"]
        for k, anchor in enumerate(chosen):
            s_k = spec.fruit_scale * rng.uniform(0.9, 1.1)
            c = hanging_center(anchor, s_k)
            col = _jitter_color(rng, rng.choice(spec.fruit_colors), 0.12)
            lines += [
                f'        def Sphere "F{k}"',
                "        {",
                f"            double radius = {APPLE_HALF_EXTENTS[0] * s_k:.4f}",
                f"            color3f[] primvars:displayColor = [{_fmt(col)}]",
                f"            double3 xformOp:translate = {_fmt(c)}",
                "            float3 xformOp:scale = (1, 1, 0.94)",
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                "        }",
            ]
        lines += ["    }"]
    # Collision: one invisible convex hull per branch (the wood the robot can hit).
    lines += ['    def Scope "WoodColliders"', "    {"]
    for b in variant.branches:
        p, f = _frustum(b["start"], b["end"], b["radius_start"], b["radius_end"], 8)
        lines += [
            f'        def Mesh "C{b["id"]}" (',
            '            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]',
            "        )",
            "        {",
            f"            int[] faceVertexCounts = [{', '.join(['3'] * (len(f) // 3))}]",
            f"            int[] faceVertexIndices = [{', '.join(map(str, f))}]",
            f"            point3f[] points = {_fmt_list(p)}",
            '            uniform token physics:approximation = "convexHull"',
            '            token visibility = "invisible"',
            "        }",
        ]
    lines += ["    }", "}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _library_key() -> str:
    h = hashlib.sha256()
    h.update(TREE_JSON.read_bytes())
    h.update(json.dumps([asdict(s) for s in TREE_LIBRARY], sort_keys=True).encode())
    h.update(f"{GENERATOR_VERSION}:{MAX_APPLE_SCALE}:{APPLE_HALF_EXTENTS}".encode())
    return h.hexdigest()[:16]


def ensure_tree_library(out_dir: Path | None = None) -> dict:
    """Build (if needed) and return the tree library index.

    Returns ``{"key", "variants": [{"name", "split", "usd", "sites", "branch_points", ...}]}``
    with sites/points in each tree's own frame (trunk base at the origin, metres, Z up).
    """
    out_dir = Path(out_dir or GENERATED_DIR / "tree_library")
    index_path = out_dir / "library.json"
    key = _library_key()
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index.get("key") == key and all(Path(v["usd"]).exists() for v in index["variants"]):
            return index
    tree = json.loads(TREE_JSON.read_text())
    variants = []
    for i, spec in enumerate(TREE_LIBRARY):
        v = make_variant(tree, spec)
        usd = out_dir / spec.name / "tree.usda"
        write_tree_usda(v, i, usd)
        heights = [p[2] for p in v.branch_points]
        variants.append({
            "index": i, "name": spec.name, "split": spec.split, "spec": asdict(spec), "usd": str(usd),
            "sites": v.sites, "branch_points": v.branch_points,
            "num_branches": len(v.branches), "num_leaves": len(v.leaves), "height": max(heights),
        })
    index = {"key": key, "generator_version": GENERATOR_VERSION, "variants": variants}
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    return index


# ---------------------------------------------------------------------------------------
# Apple sizes
# ---------------------------------------------------------------------------------------


def ensure_apple_sizes(scales: tuple[float, ...]) -> list[str]:
    """One USDA per apple scale: the YCB physics apple with its mesh scaled about its centre."""
    out = []
    for s in scales:
        path = GENERATED_DIR / "apples" / f"apple_s{int(round(s * 100)):03d}.usda"
        rel = Path("..") / ".." / APPLE_USD.relative_to(ASSET_DIR)
        text = "\n".join([
            "#usda 1.0",
            "(",
            '    defaultPrim = "Apple"',
            "    metersPerUnit = 1",
            '    upAxis = "Z"',
            ")",
            "",
            'def Xform "Apple" (',
            f"    prepend references = @{rel.as_posix()}@",
            ")",
            "{",
            f"    custom float harvest:apple_scale = {s}",
            '    over "Mesh"',
            "    {",
            f"        float3 xformOp:scale = ({s}, {s}, {s})",
            '        uniform token[] xformOpOrder = ["xformOp:scale"]',
            "    }",
            "}",
            "",
        ])
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        out.append(str(path))
    return out


# ---------------------------------------------------------------------------------------
# G1 with a torso-mounted basket
# ---------------------------------------------------------------------------------------


@dataclass
class BasketSpec:
    parent_body: str = "torso_link"
    """Robot link the basket is welded to."""
    offset: tuple[float, float, float] = (0.284, 0.0, -0.314)
    """Basket frame origin (centre of the floor's top surface) in the parent link frame [m].
    Default: in front of the torso on the body midline; back wall ~16 cm in front of the pelvis
    axis (clear of belly and thighs); rim 15 cm below the pelvis, so the resting fingers clear it
    even with the +-0.1 rad start-pose noise."""
    inner_size: tuple[float, float] = (0.22, 0.20)
    """Inner floor size along the basket x (robot forward) and y (robot left) [m]."""
    wall_height: float = 0.12
    thickness: float = 0.012
    mass: float = 0.5
    color: tuple[float, float, float] = (0.06, 0.25, 0.65)


def ensure_robot_with_basket(robot_usd: Path, spec: BasketSpec, parent_pos_in_root=(-0.0039635, 0.0, 0.044)) -> str:
    """USDA referencing ``robot_usd`` with ``basket_link`` welded to ``spec.parent_body``.

    ``parent_pos_in_root`` only seeds the basket's authored transform (the articulation
    solver places the link from the joint anyway).
    """
    key = hashlib.sha256(json.dumps([str(robot_usd), asdict(spec), GENERATOR_VERSION]).encode()).hexdigest()[:10]
    path = GENERATED_DIR / "robots" / f"g1_dex3_basket_{key}.usda"
    if path.exists():
        return str(path)
    rel = Path("..") / ".." / Path(robot_usd).resolve().relative_to(ASSET_DIR.resolve())
    hx, hy = spec.inner_size[0] / 2, spec.inner_size[1] / 2
    t, h = spec.thickness, spec.wall_height
    # (name, centre, size) in the basket frame (origin = top of the floor, at its centre).
    parts = [
        ("floor", (0.0, 0.0, -t / 2), (2 * hx + 2 * t, 2 * hy + 2 * t, t)),
        ("wall_back", (-hx - t / 2, 0.0, h / 2), (t, 2 * hy + 2 * t, h)),
        ("wall_front", (hx + t / 2, 0.0, h / 2), (t, 2 * hy + 2 * t, h)),
        ("wall_right", (0.0, -hy - t / 2, h / 2), (2 * hx, t, h)),
        ("wall_left", (0.0, hy + t / 2, h / 2), (2 * hx, t, h)),
    ]
    seed = [p + o for p, o in zip(parent_pos_in_root, spec.offset)]
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "Robot"',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "Robot" (',
        f"    prepend references = @{rel.as_posix()}@",
        ")",
        "{",
        '    def Xform "basket_link" (',
        '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
        "    )",
        "    {",
        f"        float physics:mass = {spec.mass}",
        f"        double3 xformOp:translate = {_fmt(seed)}",
        '        uniform token[] xformOpOrder = ["xformOp:translate"]',
    ]
    for name, c, size in parts:
        lines += [
            f'        def Cube "{name}" (',
            '            prepend apiSchemas = ["PhysicsCollisionAPI"]',
            "        )",
            "        {",
            "            double size = 1",
            f"            color3f[] primvars:displayColor = [{_fmt(spec.color)}]",
            f"            double3 xformOp:translate = {_fmt(c)}",
            f"            float3 xformOp:scale = {_fmt(size)}",
            '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            "        }",
        ]
    lines += [
        "    }",
        "",
        '    def PhysicsFixedJoint "basket_mount_joint"',
        "    {",
        f"        rel physics:body0 = </Robot/{spec.parent_body}>",
        "        rel physics:body1 = </Robot/basket_link>",
        f"        point3f physics:localPos0 = {_fmt(spec.offset)}",
        "        quatf physics:localRot0 = (1, 0, 0, 0)",
        "        point3f physics:localPos1 = (0, 0, 0)",
        "        quatf physics:localRot1 = (1, 0, 0, 0)",
        "    }",
        "}",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------------------
# Orchard rows around the work tree
# ---------------------------------------------------------------------------------------

APPLE_VARIETIES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "gala": ((0.80, 0.22, 0.08), (0.85, 0.35, 0.10), (0.72, 0.12, 0.07)),
    "red_delicious": ((0.55, 0.04, 0.05), (0.62, 0.06, 0.07), (0.48, 0.03, 0.05)),
    "golden": ((0.86, 0.72, 0.20), (0.80, 0.68, 0.25), (0.90, 0.78, 0.30)),
    "granny_smith": ((0.42, 0.68, 0.18), (0.50, 0.72, 0.22), (0.38, 0.62, 0.15)),
    "honeycrisp": ((0.82, 0.25, 0.10), (0.86, 0.55, 0.18), (0.75, 0.15, 0.08)),
}
"""Fruit colour palettes (linear RGB) of common apple varieties, for decorative apples."""

LEAF_GREENS = ((0.12, 0.32, 0.05), (0.09, 0.26, 0.05), (0.17, 0.37, 0.07), (0.20, 0.40, 0.09), (0.10, 0.29, 0.08))
BARKS = ((0.26, 0.13, 0.055), (0.30, 0.18, 0.09), (0.22, 0.12, 0.06), (0.34, 0.22, 0.13), (0.20, 0.11, 0.05))


@dataclass
class OrchardLayout:
    """Rows of apple trees around the robot's work tree (env-local metres; rows run along x).

    The work tree (the env's randomized, kinematic tree) sits in slot ``work_slot`` at the env
    origin; every other slot gets its own static tree with a unique shape and colouring.
    """

    rows: int = 5
    trees_per_row: int = 5
    row_spacing: float = 4.0
    """Distance between rows (y) [m]; the robot works in the aisle in front of the work row."""
    tree_spacing: float = 3.0
    """Distance between trees in a row (x) [m]."""
    work_slot: tuple[int, int] = (2, 2)
    """(row, column) of the work tree; it is placed at the env origin."""
    position_jitter: float = 0.15
    """Uniform jitter of each row tree's trunk position [m]."""
    seed: int = 0
    colliders: bool = True
    """Row trees collide (static wood). Off: visual-only rows, cheaper with many envs."""
    workspace_clearance: tuple[float, float, float, float] = (-0.35, 0.80, 0.55, 1.75)
    """Box around the robot kept free of row-tree wood: (back, forward, half width, top z) in the
    robot's frame [m]. Row trees are re-yawed (or the slot left empty) until they clear it."""


def _row_tree_spec(rng: random.Random, name: str, seed: int) -> TreeVariantSpec:
    variety = rng.choice(sorted(APPLE_VARIETIES))
    return TreeVariantSpec(
        name=name, seed=seed, split="orchard",
        height_scale=rng.uniform(0.82, 1.22), canopy_scale=rng.uniform(0.82, 1.18),
        prune_fraction=rng.uniform(0.0, 0.35), mirror=rng.random() < 0.5,
        bark_color=_jitter_color(rng, rng.choice(BARKS), 0.10),
        leaf_color=_jitter_color(rng, rng.choice(LEAF_GREENS), 0.12),
        leaf_color_jitter=rng.uniform(0.10, 0.22), leaf_keep=rng.uniform(0.6, 1.0), leaf_scale=rng.uniform(0.8, 1.3),
        leaf_multiplier=rng.randint(3, 5),
        fruit_count=rng.randint(12, 45), fruit_colors=APPLE_VARIETIES[variety], fruit_scale=rng.uniform(0.85, 1.12),
    )


def _clear_of_workspace(points, x, y, yaw, robot_pos, robot_yaw, box) -> bool:
    back, fwd, half_w, top = box
    c, s = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(-robot_yaw), math.sin(-robot_yaw)
    for px, py, pz, r in points:
        wx, wy = x + c * px - s * py - robot_pos[0], y + s * px + c * py - robot_pos[1]
        fx, ly = cr * wx - sr * wy, sr * wx + cr * wy
        if pz < top and back - r < fx < fwd + r and abs(ly) < half_w + r:
            return False
    return True


def ensure_orchard_block(layout: OrchardLayout, robot_pos, robot_yaw: float) -> dict:
    """Build (if needed) the orchard rows as one USD and return
    ``{"usd", "trees": [{"name", "slot", "x", "y", "yaw", "variety"...}], "trunks": [(x, y)], "dropped": [...]}``."""
    key_src = json.dumps([asdict(layout), list(robot_pos), robot_yaw, GENERATOR_VERSION, _library_key()], sort_keys=True)
    key = hashlib.sha256(key_src.encode()).hexdigest()[:12]
    out_dir = GENERATED_DIR / "orchard" / key
    index_path = out_dir / "orchard.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if Path(index["usd"]).exists():
            return index
    tree = json.loads(TREE_JSON.read_text())
    rng = random.Random(layout.seed)
    wr, wc = layout.work_slot
    trees, dropped = [], []
    for r in range(layout.rows):
        for c in range(layout.trees_per_row):
            if (r, c) == (wr, wc):
                continue
            name = f"row{r}_tree{c}"
            spec = _row_tree_spec(rng, name, seed=1000 + layout.seed * 100 + r * layout.trees_per_row + c)
            v = make_variant(tree, spec)
            x = (c - wc) * layout.tree_spacing + rng.uniform(-1, 1) * layout.position_jitter
            y = (r - wr) * layout.row_spacing + rng.uniform(-1, 1) * layout.position_jitter
            yaw0 = rng.uniform(0, 2 * math.pi)
            for k in range(12):
                yaw = yaw0 + k * math.pi / 6
                if _clear_of_workspace(v.branch_points, x, y, yaw, robot_pos, robot_yaw, layout.workspace_clearance):
                    break
            else:
                dropped.append(name)
                continue
            usd = out_dir / "trees" / f"{name}.usda"
            write_tree_usda(v, -1, usd, kinematic=False)
            variety = next(k for k, val in APPLE_VARIETIES.items() if val == spec.fruit_colors)
            trees.append({"name": name, "slot": [r, c], "x": x, "y": y, "yaw": yaw, "usd": str(usd), "variety": variety,
                          "height": max(p[2] for p in v.branch_points), "branches": len(v.branches),
                          "leaves": len(v.leaves), "fruit": min(spec.fruit_count, len(v.sites))})
    lines = ["#usda 1.0", "(", '    defaultPrim = "Orchard"', "    metersPerUnit = 1", '    upAxis = "Z"', ")", "",
             'def Xform "Orchard"', "{"]
    for t in trees:
        rel = Path(t["usd"]).relative_to(out_dir).as_posix()
        half = t["yaw"] / 2
        lines += [
            f'    def Xform "{t["name"]}" (',
            f"        prepend references = @./{rel}@",
            "    )",
            "    {",
            f"        double3 xformOp:translate = ({t['x']:.4f}, {t['y']:.4f}, 0)",
            f"        quatd xformOp:orient = ({math.cos(half):.6f}, 0, 0, {math.sin(half):.6f})",
            '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
        ]
        if not layout.colliders:
            lines += ['        over "WoodColliders" (', "            active = false", "        )", "        {", "        }"]
        lines += ["    }"]
    lines += ["}", ""]
    usd = out_dir / "orchard.usda"
    usd.write_text("\n".join(lines), encoding="utf-8")
    index = {"key": key, "usd": str(usd), "trees": trees, "trunks": [(t["x"], t["y"]) for t in trees], "dropped": dropped}
    index_path.write_text(json.dumps(index), encoding="utf-8")
    return index
