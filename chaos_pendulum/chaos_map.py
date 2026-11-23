"""Chaos map: how long until a double pendulum released from rest flips over.

Each pixel is a starting configuration ``(θ1, θ2)`` in ``[−π, π]²`` with both arms at
rest (θ1 on the x axis, θ2 on the y axis, +π at the top). All pixels are simulated
together, vectorized, and each is coloured by the time until either arm goes over
the top (``|θ| > π``). Pixels whose energy is too low to ever flip are skipped
up front, and pixels drop out of the simulation as soon as they flip.

Run standalone for high-resolution renders::

    uv run python -m chaos_pendulum.chaos_map --res 1000 --out chaos_map.png
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from chaos_pendulum import physics
from chaos_pendulum.physics import Params

NEVER_COLOR = (0, 0, 0)  # cannot flip, or did not flip before t_max
PENDING_COLOR = (14, 14, 22)  # still being simulated

# Colour stops for flip time on a log scale, fast flips first.
_STOPS = np.array([0.0, 0.2, 0.42, 0.65, 0.85, 1.0])
_STOP_COLORS = np.array(
    [
        (255, 250, 215),
        (255, 196, 70),
        (240, 92, 64),
        (196, 40, 120),
        (100, 36, 160),
        (34, 28, 96),
    ],
    dtype=np.float64,
)


def flip_time_colors(t: np.ndarray, t_max: float, time_unit: float) -> np.ndarray:
    """Map flip times to RGB (uint8), log-scaled in units of ``time_unit``."""
    s = np.log1p(np.asarray(t) / time_unit) / np.log1p(t_max / time_unit)
    s = np.clip(s, 0.0, 1.0)
    rgb = np.stack([np.interp(s, _STOPS, _STOP_COLORS[:, c]) for c in range(3)], axis=-1)
    return rgb.astype(np.uint8)


class ChaosMap:
    """Incrementally computed flip-time map. Call ``advance`` until ``done``."""

    def __init__(
        self,
        width: int,
        height: int,
        params: Params = Params(),
        dt: float = 0.01,
        t_max: float = 30.0,
    ) -> None:
        self.width = width
        self.height = height
        self.params = params
        self.dt = dt
        self.t_max = t_max
        self.total_steps = max(1, round(t_max / dt))
        self.steps = 0
        self.time_unit = float(np.sqrt(params.L1 / params.g))

        theta1, theta2 = self.grid_angles()
        start = physics.make_state(theta1.ravel(), theta2.ravel())
        can_flip = physics.energy(start, params) >= physics.flip_energy_threshold(params)

        # Time of first flip per pixel; inf = not (yet) flipped.
        self.flip_time = np.full(width * height, np.inf)
        self._active = np.flatnonzero(can_flip)
        self._state = np.ascontiguousarray(start[:, self._active])
        self.image = np.empty((height, width, 3), dtype=np.uint8)
        self.image[:] = NEVER_COLOR
        self.image.reshape(-1, 3)[self._active] = PENDING_COLOR

    def grid_angles(self) -> tuple[np.ndarray, np.ndarray]:
        """``(θ1, θ2)`` at every pixel centre, each of shape ``(height, width)``."""
        theta1 = -np.pi + (np.arange(self.width) + 0.5) * (2.0 * np.pi / self.width)
        theta2 = np.pi - (np.arange(self.height) + 0.5) * (2.0 * np.pi / self.height)
        return np.meshgrid(theta1, theta2)

    def angles_at(self, u: float, v: float) -> tuple[float, float]:
        """Starting angles at normalized image position ``(u, v)`` (0..1, top-left origin)."""
        return (-np.pi + 2.0 * np.pi * u, np.pi - 2.0 * np.pi * v)

    # What the app shows next to the map.
    name = "chaos map"
    legend_title = "flip time"

    def legend(self, n: int) -> tuple[np.ndarray, list[tuple[float, str]]]:
        """Colours for a legend bar ``n`` pixels tall, top first, and ``(fraction down, label)`` ticks."""
        unit = self.time_unit

        def time_at(s):  # log scale, fast flips at the top
            return unit * np.expm1(s * np.log1p(self.t_max / unit))

        ticks = [(s, f"{float(time_at(s)):.3g} s") for s in (0.0, 0.5, 1.0)]
        return flip_time_colors(time_at(np.linspace(0.0, 1.0, n)), self.t_max, self.time_unit), ticks

    def progress_text(self) -> str:
        return f"t = {self.time:4.1f} / {self.t_max:g} s · {self.active:,} pixels still swinging"

    def describe(self, u: float, v: float) -> str:
        """The starting angles at image position ``(u, v)`` and what became of them."""
        theta1, theta2 = self.angles_at(u, v)
        col = min(int(u * self.width), self.width - 1)
        row = min(int(v * self.height), self.height - 1)
        t = self.flip_time[row * self.width + col]
        if np.isfinite(t):
            outcome = f"flips after {t:.2f} s"
        elif physics.energy(physics.make_state(theta1, theta2), self.params) < physics.flip_energy_threshold(self.params):
            outcome = "can never flip (not enough energy)"
        else:
            outcome = "no flip yet" if not self.done else f"no flip within {self.t_max:g} s"
        return f"θ₁ = {theta1:+.3f}  θ₂ = {theta2:+.3f}  →  {outcome}"

    @property
    def time(self) -> float:
        return self.steps * self.dt

    @property
    def progress(self) -> float:
        return self.steps / self.total_steps

    @property
    def active(self) -> int:
        """Number of pixels still being simulated."""
        return self._active.size

    @property
    def done(self) -> bool:
        return self.steps >= self.total_steps or self._active.size == 0

    def advance(self, steps: int) -> None:
        """Run up to ``steps`` more integration steps over all still-active pixels."""
        for _ in range(steps):
            if self.done:
                break
            self._state = physics.rk4_step(self._state, self.dt, self.params)
            self.steps += 1
            flipped = (np.abs(self._state[0]) > np.pi) | (np.abs(self._state[2]) > np.pi)
            if flipped.any():
                hit = self._active[flipped]
                self.flip_time[hit] = self.time
                self.image.reshape(-1, 3)[hit] = flip_time_colors(self.time, self.t_max, self.time_unit)
                keep = ~flipped
                self._state = self._state[:, keep]
                self._active = self._active[keep]
        if self.done:
            self.image.reshape(-1, 3)[self._active] = NEVER_COLOR


class LyapunovMap:
    """How chaotic each starting position is: its largest Lyapunov exponent, per pixel.

    The pixels are the same starts as in ``ChaosMap``. Beside every pendulum rides a copy
    nudged by ``D0``; every few steps the gap between the two is measured, its growth is
    added up on a log scale, and the copy is pulled back to ``D0`` along the same direction
    (Benettin's method). The average growth rate is the exponent: near 0 for regular
    motion, well above it for chaos. The picture sharpens as the averages settle.
    """

    name = "Lyapunov map"
    legend_title = "chaos (λ)"
    D0 = 1e-8
    RENORMALIZE = 10  # steps between measurements

    grid_angles = ChaosMap.grid_angles
    angles_at = ChaosMap.angles_at

    def __init__(self, width: int, height: int, params: Params = Params(), dt: float = 0.02, t_max: float = 15.0) -> None:
        self.width = width
        self.height = height
        self.params = params
        self.dt = dt
        self.t_max = t_max
        self.total_steps = max(self.RENORMALIZE, round(t_max / dt))
        self.steps = 0
        # Colours run up to 0.75 per natural time unit √(L/g) (≈ 2.3/s on Earth), about
        # the most chaotic starts there are.
        self.lambda_max = 0.75 / float(np.sqrt(params.L1 / params.g))
        self._weight = 0.5 * (params.L1 + params.L2) / params.g  # ω² scale, as in analysis.separation

        theta1, theta2 = self.grid_angles()
        start = physics.make_state(theta1.ravel(), theta2.ravel())
        nudge = np.zeros((4, 1))
        nudge[0] = self.D0
        self._pair = np.concatenate([start, start + nudge], axis=1)  # pendulums, then their copies
        self._log_growth = np.zeros(width * height)
        self.exponent = np.zeros(width * height)
        self.image = np.empty((height, width, 3), dtype=np.uint8)
        self.image[:] = PENDING_COLOR

    @property
    def time(self) -> float:
        return self.steps * self.dt

    @property
    def progress(self) -> float:
        return self.steps / self.total_steps

    @property
    def done(self) -> bool:
        return self.steps >= self.total_steps

    def advance(self, steps: int) -> None:
        """Run up to ``steps`` more integration steps; the picture updates at each measurement."""
        n = self.width * self.height
        for _ in range(steps):
            if self.done:
                break
            self._pair = physics.rk4_step(self._pair, self.dt, self.params)
            self.steps += 1
            if self.steps % self.RENORMALIZE == 0 or self.done:
                state, copy = self._pair[:, :n], self._pair[:, n:]
                delta = copy - state
                gap = np.sqrt(delta[0] ** 2 + delta[2] ** 2 + (delta[1] ** 2 + delta[3] ** 2) * self._weight)
                gap = np.maximum(gap, 1e-300)
                self._log_growth += np.log(gap / self.D0)
                self._pair[:, n:] = state + delta * (self.D0 / gap)
                self.exponent = self._log_growth / self.time
                self.image = lyapunov_colors(self.exponent, self.lambda_max).reshape(self.height, self.width, 3)

    def legend(self, n: int) -> tuple[np.ndarray, list[tuple[float, str]]]:
        """Colours for a legend bar ``n`` pixels tall, most chaotic at the top, and its ticks."""
        values = np.linspace(self.lambda_max, 0.0, n)
        ticks = [(s, f"{self.lambda_max * (1.0 - s):.2g} /s") for s in (0.0, 0.5, 1.0)]
        return lyapunov_colors(values, self.lambda_max), ticks

    def progress_text(self) -> str:
        return f"t = {self.time:4.1f} / {self.t_max:g} s · the exponents settle as time goes on"

    def describe(self, u: float, v: float) -> str:
        theta1, theta2 = self.angles_at(u, v)
        col = min(int(u * self.width), self.width - 1)
        row = min(int(v * self.height), self.height - 1)
        rate = self.exponent[row * self.width + col]
        verdict = "chaotic" if rate > 0.15 * self.lambda_max else "regular"
        return f"θ₁ = {theta1:+.3f}  θ₂ = {theta2:+.3f}  →  λ ≈ {rate:.2f}/s ({verdict})"


def lyapunov_colors(exponent: np.ndarray, lambda_max: float) -> np.ndarray:
    """Map Lyapunov exponents to RGB (uint8): the flip-time colours, most chaotic brightest."""
    s = 1.0 - np.clip(np.asarray(exponent) / lambda_max, 0.0, 1.0)
    rgb = np.stack([np.interp(s, _STOPS, _STOP_COLORS[:, c]) for c in range(3)], axis=-1)
    return rgb.astype(np.uint8)


def save_png(image: np.ndarray, path: str | Path) -> Path:
    """Write an ``(H, W, 3)`` uint8 image to a PNG file, creating parent directories."""
    import pygame  # only needed for writing the file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width, _ = image.shape
    surface = pygame.image.frombuffer(np.ascontiguousarray(image).tobytes(), (width, height), "RGB")
    pygame.image.save(surface, str(path))
    return path


def parse_resolution(text: str) -> tuple[int, int]:
    """Parse ``"300"`` or ``"400x300"`` into ``(width, height)``."""
    parts = text.lower().split("x")
    try:
        if len(parts) == 1:
            return int(parts[0]), int(parts[0])
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"expected N or WxH, got {text!r}")


def _progress_bar(cmap: ChaosMap, started: float) -> str:
    width = 30
    filled = round(width * cmap.progress)
    return (
        f"\r[{'#' * filled}{'.' * (width - filled)}] {cmap.progress:6.1%}"
        f"  t={cmap.time:5.1f}/{cmap.t_max:g}s  active={cmap.active:>8}  {time.perf_counter() - started:5.1f}s"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render a double pendulum flip-time fractal to PNG.")
    parser.add_argument("--res", type=parse_resolution, default=(300, 300), help="N or WxH (default 300)")
    parser.add_argument("--t-max", type=float, default=30.0, help="simulated seconds before giving up (default 30)")
    parser.add_argument("--dt", type=float, default=0.01, help="RK4 step in seconds (default 0.01)")
    parser.add_argument("--g", type=float, default=9.81, help="gravity in m/s² (default 9.81)")
    parser.add_argument("--out", default=None, help="output PNG (default screenshots/chaos_map_WxH.png)")
    args = parser.parse_args(argv)

    width, height = args.res
    cmap = ChaosMap(width, height, Params(g=args.g), dt=args.dt, t_max=args.t_max)
    started = time.perf_counter()
    while not cmap.done:
        cmap.advance(10)
        sys.stderr.write(_progress_bar(cmap, started))
        sys.stderr.flush()
    sys.stderr.write(_progress_bar(cmap, started) + "\n")

    out = args.out or f"screenshots/chaos_map_{width}x{height}.png"
    print(f"saved {save_png(cmap.image, out)}")


if __name__ == "__main__":
    main()
