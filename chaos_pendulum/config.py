"""Default settings. ``__main__`` overrides some of these from the command line."""

from __future__ import annotations

from dataclasses import dataclass, field

from chaos_pendulum.physics import Params

# (name, g in m/s²), cycled with the G key.
GRAVITY_PRESETS: tuple[tuple[str, float], ...] = (
    ("Earth", 9.81),
    ("Moon", 1.62),
    ("Mars", 3.71),
    ("Jupiter", 24.79),
)

# Simulation speed multipliers, stepped with + / −.
SPEED_PRESETS: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)

BACKGROUND = (8, 9, 16)
BACKGROUND_EDGE = (2, 2, 6)
ROD_COLOR = (205, 210, 225)
BOB1_COLOR = (235, 238, 245)
PIVOT_COLOR = (150, 155, 170)
HUD_COLOR = (190, 196, 210)
HUD_DIM_COLOR = (110, 116, 132)


@dataclass
class Config:
    params: Params = field(default_factory=Params)

    # Physics: fixed RK4 step, several substeps per rendered frame.
    dt: float = 1.0 / 240.0
    max_substeps_per_frame: int = 64

    # Window.
    width: int = 1280
    height: int = 800
    fps: int = 60

    # Single-pendulum mode.
    start_angles: tuple[float, float] = (2.0, 2.6)
    trail_seconds: float = 2.5  # simulated seconds of path kept in the trail

    # Butterfly mode: neighbouring pendulums start `epsilon` radians apart in θ1.
    butterfly_n: int = 500
    butterfly_epsilon: float = 1e-6

    # Interaction.
    grab_radius_px: float = 45.0
    max_fling_omega: float = 25.0  # rad/s

    # Chaos map.
    map_resolution: tuple[int, int] = (300, 300)
    map_dt: float = 0.01
    map_t_max: float = 30.0

    # Lyapunov map: twice the simulation per pixel (each pendulum has a nudged copy), so smaller.
    lyapunov_resolution: tuple[int, int] = (200, 200)
    lyapunov_dt: float = 0.02
    lyapunov_t_max: float = 15.0

    seed: int | None = None
    screenshot_dir: str = "screenshots"
