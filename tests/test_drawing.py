import numpy as np
import pytest

from chaos_pendulum import drawing


def ring_mask(n=64, outer=24, inner=12):
    o = np.arange(n) - n / 2 + 0.5
    r = np.hypot(o[:, None], o[None, :])
    return (r <= outer) & (r >= inner)


def test_outlines_of_a_ring_are_two_closed_loops():
    strokes = drawing.outlines(ring_mask())
    assert len(strokes) == 2
    for stroke in strokes:
        assert np.hypot(*(stroke[0] - stroke[-1])) <= 1.5  # comes back to where it started
    radii = sorted(np.hypot(*(s - 32).T).mean() for s in strokes)
    assert radii == [pytest.approx(12, abs=1.5), pytest.approx(24, abs=1.5)]


def test_arms_trace_a_circle_exactly():
    t = np.arange(drawing.SAMPLES) / drawing.SAMPLES
    z = 2.0 * np.exp(2j * np.pi * t) + 0.5 * np.exp(-6j * np.pi * t)  # two arms: speeds 1 and −3
    d = drawing.FourierDrawing(z, np.ones(z.size, bool))
    big = np.abs(d.coefficients) > 1e-9
    assert sorted(drawing.FREQUENCIES[big]) == [-3, 1]
    for when in (0.0, 0.123, 0.5):
        joints = drawing.arms(d.coefficients, when)
        assert joints[0] == 0  # the chain hangs from the pivot
        assert joints[-1] == pytest.approx(2.0 * np.exp(2j * np.pi * when) + 0.5 * np.exp(-6j * np.pi * when))


def test_drawing_follows_the_outlines_and_lifts_the_pen_between_them():
    d = drawing.FourierDrawing.from_lines([(ring_mask(), (0, 0)), (ring_mask(), (80, 0))], size=2.0)
    assert np.ptp(d.curve.real) == pytest.approx(2.0, rel=0.03)  # scaled to size, centred on 0
    assert abs(d.curve.real.mean()) < 0.1
    # Inked points lie on the four circles (two rings side by side), within a pixel or so.
    xs = np.concatenate([s[:, 0] for s in drawing.outlines(ring_mask())])
    scale = 2.0 / (xs.max() + 80 - xs.min())  # mask pixels → drawing units
    inked = d.curve[d.ink]
    centres = np.array([-40 + 0j, 40 + 0j]) * scale
    r = np.min(np.abs(inked[:, None] - centres[None, :]), axis=1) / scale
    assert np.all((np.abs(r - 12) < 2.5) | (np.abs(r - 24) < 2.5))
    assert 0.5 < d.ink.mean() < 1.0  # some of the path is pen-up travel


def test_machine_draws_holds_then_morphs_into_the_next_drawing():
    t = np.arange(drawing.SAMPLES) / drawing.SAMPLES
    first = drawing.FourierDrawing(np.exp(2j * np.pi * t), np.ones(t.size, bool))
    second = drawing.FourierDrawing(0.5 * np.exp(4j * np.pi * t), np.ones(t.size, bool))
    m = drawing.Machine(first)
    spans = [m.advance(0.125, 0.1) for _ in range(8)]
    assert m.phase == "hold" and m.progress == 1.0
    covered = sum(b - a for a, b in spans)
    assert covered == pytest.approx(drawing.FINE, abs=2)  # the pen inked the whole loop once

    m.show(second)
    assert m.phase == "morph" and m.advance(0.05, 0.6) is None
    halfway = m.coefficients.copy()
    assert not np.allclose(halfway, first.coefficients) and not np.allclose(halfway, second.coefficients)
    m.advance(0.05, 0.7)
    assert m.phase == "draw" and m.generation == 1
    # The new drawing starts at its beginning, wherever the arms had spun to.
    assert drawing.arms(m.coefficients, m.t)[-1] == pytest.approx(second.curve[0])
    span = m.advance(0.25, 0.1)
    assert span == (0, drawing.FINE // 4)
