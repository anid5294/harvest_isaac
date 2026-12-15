"""Pure Torch checks for distal-guide geometry and bounded joint steps."""
import importlib.util
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch
from types import SimpleNamespace

import torch


def load_module():
    root = Path(__file__).parents[1] / "harvest_rl/harvest_rl"
    package = types.ModuleType("_finger_ik_test")
    package.__path__ = [str(root)]
    compat = types.ModuleType("_finger_ik_test.compat")
    compat.as_torch = lambda value: value
    compat.canonical_quat = lambda value: value
    spec = importlib.util.spec_from_file_location(
        "_finger_ik_test.finger_contact_ik", root / "finger_contact_ik.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {package.__name__: package, compat.__name__: compat}):
        spec.loader.exec_module(module)
    return module


module = load_module()


def test_closest_triangle_point_interior_edge_and_vertex():
    triangle = torch.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])

    interior = module.closest_triangle_point(torch.tensor([.2, .3, 2.]), triangle)
    torch.testing.assert_close(interior, torch.tensor([.2, .3, 0.]))

    edge = module.closest_triangle_point(torch.tensor([.8, .8, 0.]), triangle)
    torch.testing.assert_close(edge, torch.tensor([.5, .5, 0.]))

    vertex = module.closest_triangle_point(torch.tensor([-1., -1., 0.]), triangle)
    torch.testing.assert_close(vertex, torch.tensor([0., 0., 0.]))


def test_closest_triangle_point_handles_degenerate_triangle():
    degenerate = torch.tensor([[[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]]])
    closest = module.closest_triangle_point(torch.tensor([1., 1., 0.]), degenerate)
    torch.testing.assert_close(closest, torch.tensor([1., 0., 0.]))


def test_radial_joint_step_seeks_negative_gap_derivative():
    # J maps positive joint motion to +x; radial is +x, so inward motion is negative.
    jacobian = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    radial = torch.tensor([1., 0., 0.])
    delta = module.radial_joint_step(
        jacobian, radial, gap=.01,
        lower_delta=torch.tensor([-.1, -.1]), upper_delta=torch.tensor([.1, .1]))
    assert delta[0] < 0
    torch.testing.assert_close(delta[1], torch.tensor(0.), atol=1e-6, rtol=0.)


def test_radial_joint_step_obeys_delta_bounds():
    jacobian = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    delta = module.radial_joint_step(
        jacobian, torch.tensor([1., 0., 0.]), gap=.01,
        lower_delta=torch.tensor([-.001, -.0002]),
        upper_delta=torch.tensor([.0005, .0002]))
    assert bool((delta >= torch.tensor([-.001, -.0002])).all())
    assert bool((delta <= torch.tensor([.0005, .0002])).all())


def test_radial_joint_step_is_finite_at_zero_jacobian():
    delta = module.radial_joint_step(
        torch.zeros(3, 2), torch.tensor([1., 0., 0.]), gap=-.01,
        lower_delta=torch.tensor([-.01, -.01]), upper_delta=torch.tensor([.01, .01]))
    assert bool(torch.isfinite(delta).all())


def test_rotate_xyzw_and_inverse_quaternion():
    # A quarter turn about z maps +x to +y; conjugation maps it back.
    half = torch.sqrt(torch.tensor(.5))
    quat = torch.tensor([0., 0., half, half])
    vector = torch.tensor([[1., 0., 0.]])
    rotated = module.rotate(quat, vector)
    torch.testing.assert_close(rotated, torch.tensor([[0., 1., 0.]]), atol=1e-6, rtol=0.)
    inverse = torch.cat((-quat[:3], quat[3:]))
    torch.testing.assert_close(module.rotate(inverse, rotated), vector, atol=1e-6, rtol=0.)


def test_class_resolves_shuffled_names_and_holds_loaded_groups():
    root = Path(__file__).parents[1] / "harvest_rl/harvest_rl"
    asset = json.loads((root / "assets/dex3_distal_hulls.json").read_text())
    link_names = list(asset["links"])
    body_names = ["pelvis"] + list(reversed(link_names)) + ["unrelated_body"]
    prefixes = [name.rsplit("_", 2)[0] for name in link_names]
    group_joints = {prefix: [prefix + "_joint_1", prefix + "_joint_0"]
                    for prefix in prefixes}
    ctrl_names = ["other_joint_" + str(i) for i in range(7)]
    for prefix in reversed(prefixes):
        ctrl_names.extend(group_joints[prefix])
    contact_names = list(reversed(link_names)) + ["unrelated_contact"]

    robot = SimpleNamespace(
        body_names=body_names,
        root_physx_view=SimpleNamespace(
            get_jacobians=lambda: torch.zeros(1, len(body_names) - 1, 6, len(ctrl_names))),
        data=SimpleNamespace(
            body_pos_w=torch.zeros(1, len(body_names), 3),
            body_quat_w=torch.tensor([[[0., 0., 0., 1.]] * len(body_names)])))
    env = SimpleNamespace(
        _robot=robot, ctrl_joint_names=ctrl_names, contact_body_names=contact_names,
        device="cpu", ctrl_joint_ids=list(range(len(ctrl_names))),
        scene=SimpleNamespace(env_origins=torch.zeros(1, 3)),
        cfg=SimpleNamespace(fruit=SimpleNamespace(radius=.04)),
        _joint_targets=torch.zeros(1, len(ctrl_names)),
        _ctrl_lower=torch.full((1, len(ctrl_names)), -1.),
        _ctrl_upper=torch.full((1, len(ctrl_names)), 1.))

    controller = module.FingerContactIK(env)
    assert len(controller.guides) == len(link_names)
    for name, body_id, controlled, force_ids, _triangles in controller.guides:
        prefix = name.rsplit("_", 2)[0]
        assert body_names[body_id] == name
        assert [ctrl_names[i] for i in controlled] == group_joints[prefix]
        assert [contact_names[i] for i in force_ids] == [name]

    current = torch.linspace(-.5, .5, len(ctrl_names)-7)
    state = {
        "finger_contact_force": torch.full((1, len(contact_names)), 20.),
        "apple_pos": torch.tensor([[.1, .2, .3]]),
        "ctrl_joint_pos": torch.zeros(1, len(ctrl_names)),
    }
    state_before = {key: value.clone() for key, value in state.items()}
    result, diagnostics = controller.update(state, current)
    torch.testing.assert_close(result, current)
    assert all(entry["loaded"] for entry in diagnostics.values())
    for key, before in state_before.items():
        torch.testing.assert_close(state[key], before)
