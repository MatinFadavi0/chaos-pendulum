"""The drawing machine: a chain of spinning arms whose tip draws a chosen outline.

A real pendulum can't be steered to draw a picture (that's chaos). A chain of arms that
each spin at their own constant speed can: any closed path z(t), with t going 0 → 1, is a
Fourier series Σ c_k·e^{2πikt}. Joining the vectors c_k·e^{2πikt} end to end gives a chain
of arms spinning at speeds k = 0, ±1, ±2, …, and the end of the chain traces the path.

Drawings come from text: letter outlines traced from a mask that ``render.text_lines``
renders. Every drawing uses the same set of frequencies, so one drawing can morph smoothly
into the next. Pure NumPy, no pygame.
"""

from __future__ import annotations

import math

import numpy as np

ARMS = 1201  # frequencies −600 … 600
SAMPLES = 8192  # points the outline is resampled to before the FFT
FINE = 4 * SAMPLES  # resolution of the precomputed curve the ink follows

# Arm order along the chain: 0, 1, −1, 2, −2, … (slow, big arms near the pivot).
FREQUENCIES = np.array([0] + [s * k for k in range(1, ARMS // 2 + 1) for s in (1, -1)])

# Orthogonal steps first: tracing then follows each outline all the way round instead of
# cutting corners and leaving fragments behind.
_NEIGHBOURS = ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, -1), (-1, 1), (1, 1), (1, -1))


def outlines(mask: np.ndarray, min_length: int = 6) -> list[np.ndarray]:
    """Boundary pixels of a binary ``(y, x)`` mask, linked into polylines of ``(x, y)`` points."""
    padded = np.pad(mask.astype(bool), 1)
    inner = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return link(mask & ~inner, min_length)


def link(pixels: np.ndarray, min_length: int = 6) -> list[np.ndarray]:
    """Link a binary ``(y, x)`` image of thin lines into polylines of ``(x, y)`` points."""
    left = set(zip(*np.nonzero(pixels)))
    strokes = []
    while left:
        start = left.pop()
        stroke = [start]
        for grow_front in (False, True):  # walk one way from the start, then the other
            y, x = start
            while True:
                step = next(((y + dy, x + dx) for dy, dx in _NEIGHBOURS if (y + dy, x + dx) in left), None)
                if step is None:
                    break
                left.discard(step)
                stroke.insert(0, step) if grow_front else stroke.append(step)
                y, x = step
        if len(stroke) >= min_length:
            strokes.append(np.array(stroke, float)[:, ::-1])
    return strokes


def smooth(stroke: np.ndarray, closed: bool, width: int = 5, passes: int = 2) -> np.ndarray:
    """Moving average along a stroke, to iron out the pixel staircase of traced outlines."""
    if len(stroke) <= width:
        return stroke
    kernel = np.ones(width) / width
    half = width // 2
    for _ in range(passes):
        padded = np.vstack([stroke[-half:], stroke, stroke[:half]]) if closed else np.pad(stroke, ((half, half), (0, 0)), mode="edge")
        stroke = np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(2)], axis=1)
    return stroke


def _from_pen(stroke: np.ndarray, pen: np.ndarray) -> np.ndarray:
    """Smooth a stroke and start it where the pen is closest: closed loops are rotated to
    their nearest point (and closed again), open strokes reversed if their far end is nearer."""
    closed = np.hypot(*(stroke[0] - stroke[-1])) <= 1.5
    stroke = smooth(stroke, closed)
    if closed:
        stroke = np.roll(stroke, -int(np.argmin(np.hypot(*(stroke - pen).T))), axis=0)
        return np.vstack([stroke, stroke[:1]])
    return stroke[::-1] if np.hypot(*(stroke[-1] - pen)) < np.hypot(*(stroke[0] - pen)) else stroke


def writing_order(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """Order strokes left to right like handwriting, each starting where the pen is closest."""
    ordered = []
    for stroke in sorted(strokes, key=lambda s: s[:, 0].min()):
        pen = ordered[-1][-1] if ordered else stroke[np.argmin(stroke[:, 0])]
        ordered.append(_from_pen(stroke, pen))
    return ordered


def closed_path(strokes: list[np.ndarray], samples: int = SAMPLES) -> tuple[np.ndarray, np.ndarray]:
    """One closed path through all strokes, resampled evenly by arc length.

    Returns complex points ``x + iy`` and, per point, whether the pen is down (False on the
    jumps between strokes and the final jump back to the start).
    """
    points, ink = [], []
    for stroke in strokes:
        points.append(stroke)
        ink.append(np.r_[False, np.ones(len(stroke) - 1, bool)])  # arriving at a stroke is a jump
    points.append(strokes[0][:1])
    ink.append(np.array([False]))
    points = np.vstack(points)
    ink = np.concatenate(ink)
    arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    s = np.linspace(0.0, arc[-1], samples, endpoint=False)
    z = np.interp(s, arc, points[:, 0]) + 1j * np.interp(s, arc, points[:, 1])
    # The segment ending at point j is inked if ink[j]; find which segment each sample is on.
    segment_end = np.clip(np.searchsorted(arc, s, side="right"), 1, len(ink) - 1)
    return z, ink[segment_end]


class FourierDrawing:
    """A closed path as a chain of ``ARMS`` spinning arms.

    ``coefficients[i]`` is arm ``i`` at t = 0 (it spins at ``FREQUENCIES[i]`` turns per
    cycle). ``curve``/``ink`` are the traced curve and pen state at ``FINE`` steps.
    """

    def __init__(self, z: np.ndarray, ink: np.ndarray) -> None:
        spectrum = np.fft.fft(z) / z.size
        self.coefficients = spectrum[FREQUENCIES % z.size]
        self.curve = curve(self.coefficients)
        self.ink = _lift_near_jumps(ink[np.arange(FINE) * ink.size // FINE])
        self.length = float(np.sum(np.abs(np.diff(self.curve))))

    @classmethod
    def from_lines(cls, lines: list[tuple[np.ndarray, tuple[int, int]]], size: float) -> FourierDrawing:
        """Trace text lines, each a ``(y, x)`` mask at an ``(x, y)`` offset, top line first and
        left to right, scaled to ``size`` across and centred on 0."""
        strokes = []
        for mask, offset in lines:
            strokes += [stroke + offset for stroke in writing_order(outlines(mask))]
        if not strokes:
            raise ValueError("nothing to draw")
        z, ink = closed_path(strokes)
        span = max(np.ptp(z.real), np.ptp(z.imag), 1e-9)
        z = (z - (z.real.min() + np.ptp(z.real) / 2) - 1j * (z.imag.min() + np.ptp(z.imag) / 2)) * (size / span)
        return cls(z, ink)


def _lift_near_jumps(ink: np.ndarray) -> np.ndarray:
    """Sharp jumps between strokes make the series ring a little; lift the pen a few steps
    either side of every pen-up stretch so the ringing never gets inked."""
    margin = FINE // 1500
    up = np.r_[~ink[-margin:], ~ink, ~ink[:margin]].astype(np.int32)  # wraps round: the path is closed
    count = np.r_[0, np.cumsum(up)]
    near_up = count[2 * margin + 1 :] - count[: -2 * margin - 1] > 0
    return ink & ~near_up


def curve(coefficients: np.ndarray, steps: int = FINE) -> np.ndarray:
    """The path the chain's tip traces, sampled at ``steps`` evenly spaced times."""
    spectrum = np.zeros(steps, complex)
    spectrum[FREQUENCIES % steps] = coefficients
    return np.fft.ifft(spectrum) * steps


def arms(coefficients: np.ndarray, t: float) -> np.ndarray:
    """Joint positions of the chain at time ``t`` (in cycles): the pivot, then the end of each arm."""
    return np.r_[0j, np.cumsum(coefficients * np.exp(2j * np.pi * FREQUENCIES * t))]


class Machine:
    """Runs drawings one after another: draw, hold the finished drawing, then fade the ink
    while the arms morph into the next drawing (or the same one again, to redraw it).

    Time ``t`` (in cycles) runs on forever and ``coefficients`` are the arms as they are
    now, rotated so that ``arms(coefficients, t)`` is the chain. The chain never jumps:
    during a morph the spinning arms blend into the next drawing's starting pose, and that
    drawing then begins with its first stroke.
    """

    HOLD = 3.0  # seconds a finished drawing stays up
    MORPH = 1.2  # seconds to fade the ink and morph the arms

    def __init__(self, drawing: FourierDrawing) -> None:
        self.drawing = drawing
        self.coefficients = drawing.coefficients.copy()
        self.t = 0.0
        self.start = 0.0  # t when the current drawing started
        self.phase = "draw"  # draw → hold → morph → draw …
        self.timer = 0.0
        self.generation = 0  # counts drawings started, so the renderer knows to clear the ink
        self._morph_from = self.coefficients

    @property
    def progress(self) -> float:
        return min(self.t - self.start, 1.0) if self.phase == "draw" else 1.0 if self.phase == "hold" else 0.0

    @property
    def ink_fade(self) -> float:
        """How far the ink has faded (0 → 1) during a morph."""
        return min(self.timer / self.MORPH, 1.0) if self.phase == "morph" else 0.0

    def show(self, drawing: FourierDrawing) -> None:
        """Fade out what's drawn and morph into ``drawing``."""
        self.drawing = drawing
        self._morph_from = self.coefficients
        self.phase = "morph"
        self.timer = 0.0

    def advance(self, cycles: float, dt: float) -> tuple[int, int] | None:
        """Turn the arms ``cycles`` further (``dt`` real seconds pass). Returns the range of
        ``FINE`` steps along the drawing's curve that the pen covered, or ``None``."""
        t0 = self.t
        self.t += cycles
        if self.phase == "draw":
            end = min(self.t, self.start + 1.0)
            if self.t >= self.start + 1.0:
                self.phase, self.timer = "hold", 0.0
            return math.floor((t0 - self.start) * FINE), math.floor((end - self.start) * FINE)
        self.timer += dt
        if self.phase == "hold" and self.timer >= self.HOLD:
            self.show(self.drawing)
        elif self.phase == "morph":
            a = min(self.timer / self.MORPH, 1.0)
            a = a * a * (3.0 - 2.0 * a)  # smoothstep
            # The next drawing held still at its start: rotating its arms back by t cancels the spin.
            target = self.drawing.coefficients * np.exp(-2j * np.pi * FREQUENCIES * self.t)
            self.coefficients = self._morph_from + (target - self._morph_from) * a
            if self.timer >= self.MORPH:
                self.coefficients = target
                self.phase, self.start = "draw", self.t
                self.generation += 1
        return None
