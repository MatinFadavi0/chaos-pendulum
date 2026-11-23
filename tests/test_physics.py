import numpy as np
import pytest

from chaos_pendulum import physics
from chaos_pendulum.chaos_map import ChaosMap
from chaos_pendulum.physics import Params

DT = 1.0 / 240.0


def test_energy_roughly_conserved_over_short_chaotic_run():
    p = Params()
    state = physics.make_state(2.0, 2.6)
    e0 = physics.energy(state, p)
    state = physics.simulate(state, DT, 10 * 240, p)
    drift = abs(physics.energy(state, p) - e0) / physics.energy_scale(p)
    assert drift < 1e-5
    assert np.abs(state[[0, 2]]).max() > np.pi  # it really was chaotic (an arm flipped)


def test_energy_conserved_with_unequal_masses_and_lengths():
    p = Params(m1=2.0, m2=0.5, L1=1.3, L2=0.7, g=3.71)
    state = physics.make_state(-1.7, 2.9, 0.5, -1.0)
    e0 = physics.energy(state, p)
    state = physics.simulate(state, DT, 10 * 240, p)
    assert abs(physics.energy(state, p) - e0) / physics.energy_scale(p) < 1e-5


def test_vectorized_matches_single_pendulum_results():
    p = Params()
    rng = np.random.default_rng(0)
    th1, th2 = rng.uniform(-3, 3, (2, 16))
    w1, w2 = rng.uniform(-2, 2, (2, 16))
    batch = physics.simulate(physics.make_state(th1, th2, w1, w2), DT, 240, p)
    for i in range(16):
        single = physics.simulate(physics.make_state(th1[i], th2[i], w1[i], w2[i]), DT, 240, p)
        np.testing.assert_allclose(batch[:, i], single, rtol=0, atol=1e-9)


def test_grid_shaped_batches_work():
    p = Params()
    theta1, theta2 = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-2, 2, 3))
    state = physics.make_state(theta1, theta2)
    assert state.shape == (4, 3, 5)
    out = physics.rk4_step(state, DT, p)
    np.testing.assert_allclose(out[:, 1, 2], physics.rk4_step(state[:, 1, 2], DT, p))


def test_hanging_at_rest_is_an_equilibrium():
    p = Params()
    state = physics.simulate(physics.make_state(0.0, 0.0), DT, 240, p)
    np.testing.assert_allclose(state, 0.0, atol=1e-12)


def test_small_oscillation_matches_normal_mode():
    # Equal masses and lengths: the slow mode has θ2 = √2·θ1 and ω² = (2 − √2)·g/L.
    p = Params()
    amp = 1e-3
    expected_period = 2 * np.pi / np.sqrt((2 - np.sqrt(2)) * p.g / p.L1)
    state = physics.make_state(amp, np.sqrt(2) * amp)
    theta1 = []
    for _ in range(int(3 * expected_period / DT)):
        theta1.append(state[0])
        state = physics.rk4_step(state, DT, p)
    theta1 = np.array(theta1)
    crossings = np.flatnonzero((theta1[:-1] > 0) & (theta1[1:] <= 0))
    # Linear interpolation of each downward zero crossing for sub-step precision.
    times = (crossings + theta1[crossings] / (theta1[crossings] - theta1[crossings + 1])) * DT
    assert np.mean(np.diff(times)) == pytest.approx(expected_period, rel=1e-4)
    assert state[2] / state[0] == pytest.approx(np.sqrt(2), rel=1e-3)


def test_tip_ik_round_trip():
    p = Params(L1=1.2, L2=0.8)
    rng = np.random.default_rng(1)
    for th1, th2 in rng.uniform(-np.pi, np.pi, (50, 2)):
        _, _, x2, y2 = physics.positions(physics.make_state(th1, th2), p)
        a, b = physics.solve_tip_ik(x2, y2, p, th1 + 0.02, th2 - 0.02)
        _, _, x, y = physics.positions(physics.make_state(a, b), p)
        assert (x, y) == pytest.approx((x2, y2), abs=1e-7)
        # The two elbow solutions are 2·|wrap(θ2 − θ1)|-ish apart; when clearly separated,
        # the one nearest the hint (the original) must be chosen.
        if abs(physics.wrap_angle(th2 - th1)) > 0.2:
            assert a == pytest.approx(th1, abs=1e-6)


def test_tip_ik_out_of_reach_points_straight_at_target():
    p = Params()
    a, b = physics.solve_tip_ik(5.0, 0.0, p, 0.0, 0.0)  # far to the right
    assert a == pytest.approx(np.pi / 2, abs=1e-3)
    assert b == pytest.approx(np.pi / 2, abs=1e-3)


def test_angles_stay_unwrapped_near_hint():
    assert physics.angle_of(0.0, -1.0, near=4 * np.pi) == pytest.approx(4 * np.pi)
    assert physics.angle_of(1.0, 0.0, near=-2 * np.pi) == pytest.approx(-1.5 * np.pi)


def test_butterfly_ensemble_starts_together_then_diverges():
    p = Params()
    n, eps = 50, 1e-6
    state = physics.make_state(2.0 + (np.arange(n) - n // 2) * eps, 2.6)

    def tip_spread(s):
        _, _, x2, y2 = physics.positions(s, p)
        return np.hypot(x2 - x2.mean(), y2 - y2.mean()).max()

    assert tip_spread(state) < 1e-4
    state = physics.simulate(state, DT, 240, p)
    assert tip_spread(state) < 1e-2  # still visually one pendulum after a second
    state = physics.simulate(state, DT, 9 * 240, p)
    assert tip_spread(state) > 0.5  # metres apart after ten


def test_chaos_map_respects_energy_bound_and_symmetry():
    p = Params()
    cmap = ChaosMap(40, 40, p, dt=0.01, t_max=5.0)
    while not cmap.done:
        cmap.advance(50)
    theta1, theta2 = cmap.grid_angles()
    energies = physics.energy(physics.make_state(theta1, theta2), p).ravel()
    forbidden = energies < physics.flip_energy_threshold(p)
    assert forbidden.any() and (~forbidden).any()
    assert np.all(np.isinf(cmap.flip_time[forbidden]))
    assert np.isfinite(cmap.flip_time).sum() > 0.3 * cmap.flip_time.size
    # (θ1, θ2) → (−θ1, −θ2) mirrors the motion, so the map is point-symmetric.
    grid = cmap.flip_time.reshape(40, 40)
    same = np.isclose(grid, grid[::-1, ::-1]) | (np.isinf(grid) & np.isinf(grid[::-1, ::-1]))
    assert same.mean() > 0.98
    assert cmap.image.shape == (40, 40, 3) and cmap.image.dtype == np.uint8


def test_lyapunov_map_finds_order_in_the_middle_and_chaos_outside():
    from chaos_pendulum.chaos_map import LyapunovMap

    lmap = LyapunovMap(40, 40, Params(), dt=0.02, t_max=15.0)
    while not lmap.done:
        lmap.advance(50)
    exponent = lmap.exponent.reshape(40, 40)
    assert exponent[18:22, 18:22].max() < 0.2  # small swings near hanging still: regular
    assert np.median(exponent[:6, :6]) > 0.8  # both arms started high: chaotic
    # (θ1, θ2) → (−θ1, −θ2) mirrors the motion, so the map is point-symmetric.
    assert np.mean(np.isclose(exponent, exponent[::-1, ::-1], atol=0.15)) > 0.9
    assert lmap.image.shape == (40, 40, 3) and lmap.image.dtype == np.uint8
    assert "regular" in lmap.describe(0.5, 0.5) and "chaotic" in lmap.describe(0.05, 0.05)
