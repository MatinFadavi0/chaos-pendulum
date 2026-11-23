import math

import numpy as np
import pytest

from chaos_pendulum import analysis, physics
from chaos_pendulum.chain import Chain
from chaos_pendulum.physics import Params

DT = 1.0 / 240.0


def spread_history(start, seconds=10.0, n=200):
    p = Params()
    state = physics.make_state(start[0] + (np.arange(n) - n // 2) * 1e-6, start[1])
    times, values = [], []
    for k in range(round(seconds * 60)):
        state = physics.simulate(state, DT, 4, p)
        times.append((k + 1) / 60)
        values.append(analysis.spread(state, n // 2, p))
    return times, values


def test_chaotic_swarm_spreads_exponentially_and_a_calm_one_does_not():
    times, values = spread_history((2.0, 2.6))
    fit = analysis.lyapunov(times, values)
    assert fit is not None and 0.5 < fit[0] < 10.0  # positive Lyapunov exponent, per second
    assert values[-1] > values[0] + 3  # thousands of times further apart

    calm_times, calm_values = spread_history((0.3, 0.4))
    assert analysis.lyapunov(calm_times, calm_values) is None
    assert abs(calm_values[-1] - calm_values[0]) < 0.5


def test_section_crossing_finds_the_inner_arm_passing_the_bottom():
    before = np.array([-0.1, 2.0, 0.5, 1.0])
    after = np.array([0.1, 2.0, 0.7, 3.0])
    theta2, omega2 = analysis.section_crossing(before, after)
    assert theta2 == pytest.approx(0.6) and omega2 == pytest.approx(2.0)  # halfway
    assert analysis.section_crossing(after, before) is None  # swinging left doesn't count
    # Going over the top (θ1 = π → −π) isn't a pass through the bottom.
    assert analysis.section_crossing(np.array([math.pi - 0.05, 3, 0, 0]), np.array([math.pi + 0.05, 3, 0, 0])) is None


def test_regular_motion_draws_a_closed_curve_in_the_section():
    p = Params()
    state = physics.make_state(0.3, 0.42)
    dots = []
    for _ in range(240 * 200):
        new = physics.rk4_step(state, DT, p)
        crossing = analysis.section_crossing(state, new)
        if crossing:
            dots.append(crossing)
        state = new
    dots = np.array(dots)
    assert len(dots) > 50
    # Quasi-periodic: the dots stay on a thin curve, a small region of the plane.
    assert np.ptp(dots[:, 0]) < 1.5 and np.ptp(dots[:, 1]) < 6.0


def test_two_link_chain_is_the_double_pendulum():
    chain = Chain(2)
    chain.state = np.array([[2.0, 2.6], [0.3, -0.2]])
    double = physics.make_state(2.0, 2.6, 0.3, -0.2)
    for _ in range(240):
        chain.step(DT)
        double = physics.rk4_step(double, DT, Params())
    np.testing.assert_allclose(chain.state, double[[0, 2, 1, 3]].reshape(2, 2), atol=1e-12)


@pytest.mark.parametrize("links", [3, 6])
def test_chain_conserves_energy(links):
    chain = Chain(links)
    chain.state[0] = np.linspace(2.0, 2.6, links)
    e0 = chain.energy()
    for _ in range(round(10 * 120 * links)):
        chain.step(1.0 / (120 * links))
    assert abs(chain.energy() - e0) / chain.energy_scale() < 1e-4
    assert np.ptp(chain.state[0]) > 0.5  # it really moved
