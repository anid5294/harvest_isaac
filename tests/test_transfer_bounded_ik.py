"""CPU-only checks for the transfer controller's constrained DLS solve."""

import importlib.util
from pathlib import Path

import torch


_path = Path(__file__).parents[1] / "harvest_rl/harvest_rl/bounded_ik.py"
_spec = importlib.util.spec_from_file_location("transfer_bounded_ik", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
bounded_dls = _module.bounded_dls


def tensor(value):
    return torch.tensor(value, dtype=torch.float64)


def test_unconstrained_with_posture():
    torch.manual_seed(13)
    j = torch.randn(6, 7, dtype=torch.float64)
    e = torch.randn(6, dtype=torch.float64)
    posture = torch.randn(7, dtype=torch.float64) * .1
    expected = torch.linalg.solve(j.T @ j + .04 * torch.eye(7), j.T @ e + .04 * posture)
    actual, residual = bounded_dls(j, e, tensor([-10.] * 7), tensor([10.] * 7),
                                 damping=.2, posture_delta=posture)
    torch.testing.assert_close(actual, expected)
    assert residual < 1e-10


def test_bound_reallocates_to_free_joint():
    x, residual = bounded_dls(tensor([[1., 1.]]), tensor([1.]), tensor([0., 0.]),
                             tensor([.1, 2.]), damping=.01)
    torch.testing.assert_close(x, tensor([.1, .9 / 1.0001]))
    assert residual < 1e-10


def test_lower_upper_and_release_kkt():
    # Start at the lower bound of every joint: the third bound must release.
    x, residual = bounded_dls(torch.eye(3, dtype=torch.float64), tensor([-2., 2., .5]),
                             tensor([0., 0., 0.]), tensor([1., 1., 1.]), damping=.1)
    torch.testing.assert_close(x, tensor([0., 1., .5 / 1.01]))
    assert residual < 1e-10


def test_singular_jacobian():
    j = tensor([[1., 1., 0.], [1., 1., 0.]])
    x, residual = bounded_dls(j, tensor([1., 1.]), tensor([-2.] * 3), tensor([2.] * 3))
    assert bool(torch.isfinite(x).all())
    torch.testing.assert_close(x, tensor([2. / 4.0025, 2. / 4.0025, 0.]))
    assert residual < 1e-10


def test_fixed_bounds():
    x, residual = bounded_dls(tensor([[1., 1.]]), tensor([1.]), tensor([.2, 0.]),
                             tensor([.2, 2.]), damping=.1)
    torch.testing.assert_close(x, tensor([.2, .8 / 1.01]))
    assert residual < 1e-10
    x, residual = bounded_dls(tensor([[1., 1.]]), tensor([10.]), tensor([.2, .3]),
                             tensor([.2, .3]))
    torch.testing.assert_close(x, tensor([.2, .3]))
    assert residual == 0
