"""Drawing: pendulums, fading trails, the butterfly swarm, the chaos map, and the HUD."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pygame

from chaos_pendulum import config, physics
from chaos_pendulum.chaos_map import ChaosMap, flip_time_colors
from chaos_pendulum.physics import Params


def hsv_to_rgb(h, s, v) -> np.ndarray:
    """Vectorized HSV → RGB. Inputs in [0, 1] (hue wraps); returns shape ``(..., 3)`` in [0, 1]."""
    h, s, v = np.broadcast_arrays(np.asarray(h, float), np.asarray(s, float), np.asarray(v, float))
    k = (np.array([5.0, 3.0, 1.0]) + 6.0 * h[..., None]) % 6.0
    return v[..., None] - (v * s)[..., None] * np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)


def speed_hue(speed, params: Params):
    """Hue for a tip speed: slow is violet-blue, fast is red."""
    v_ref = 2.0 * math.sqrt(params.g * (params.L1 + params.L2))
    return 0.72 * (1.0 - np.clip(np.asarray(speed) / v_ref, 0.0, 1.0))


def bloom(source: pygame.Surface, target: pygame.Surface, pos, factor: int = 4) -> None:
    """Add a soft glow of ``source`` onto ``target`` (cheap blur by down- and up-scaling)."""
    w, h = source.get_size()
    small = pygame.transform.smoothscale(source, (max(1, w // factor), max(1, h // factor)))
    target.blit(pygame.transform.smoothscale(small, (w, h)), pos, special_flags=pygame.BLEND_ADD)


class View:
    """Maps world coordinates (metres, pivot at origin, y up) to the screen."""

    def __init__(self, size: tuple[int, int], params: Params) -> None:
        self.resize(size, params)

    def resize(self, size: tuple[int, int], params: Params) -> None:
        w, h = size
        self.size = size
        reach_px = 0.4 * min(w, h)
        self.scale = reach_px / (params.L1 + params.L2)
        self.pivot = (w / 2.0, 0.45 * h)
        self.bob_radius = max(4.0, 0.034 * reach_px)
        # Square around the pivot that contains every reachable bob, used for offscreen layers.
        half = math.ceil(reach_px + self.bob_radius + 4)
        self.box = pygame.Rect(round(self.pivot[0]) - half, round(self.pivot[1]) - half, 2 * half, 2 * half)

    def to_screen(self, x, y):
        return self.pivot[0] + x * self.scale, self.pivot[1] - y * self.scale

    def to_world(self, sx, sy):
        return (sx - self.pivot[0]) / self.scale, (self.pivot[1] - sy) / self.scale


def make_background(size: tuple[int, int]) -> pygame.Surface:
    """Dark background with a soft vignette."""
    w, h = size
    x = np.linspace(-1.0, 1.0, w)[:, None]
    y = np.linspace(-1.0, 1.0, h)[None, :]
    t = np.clip(np.sqrt(x * x + y * y) / math.sqrt(2.0), 0.0, 1.0) ** 1.5
    center = np.array(config.BACKGROUND, float)
    edge = np.array(config.BACKGROUND_EDGE, float)
    pixels = center + (edge - center) * t[..., None]
    return pygame.surfarray.make_surface(pixels.astype(np.uint8))


class Trail:
    """Recent path of the second bob, fading with age and coloured by speed."""

    def __init__(self, seconds: float, dt: float) -> None:
        self.seconds = seconds
        self.points: deque[tuple[float, float, float, float]] = deque(maxlen=int(seconds / dt) + 8)
        self._surface: pygame.Surface | None = None

    def clear(self) -> None:
        self.points.clear()

    def push(self, x: float, y: float, speed: float, t: float) -> None:
        self.points.append((x, y, speed, t))

    def draw(self, target: pygame.Surface, view: View, params: Params, now: float, head=None) -> None:
        """Draw the trail; ``head`` = ``(x, y, speed)`` extends it to the bob as rendered."""
        while self.points and self.points[0][3] < now - self.seconds:
            self.points.popleft()
        pts = list(self.points)
        if head is not None:
            pts.append((*head, now))
        if len(pts) < 2:
            return

        box = view.box
        if self._surface is None or self._surface.get_size() != box.size:
            self._surface = pygame.Surface(box.size)
        layer = self._surface
        layer.fill((0, 0, 0))

        data = np.array(pts)
        sx, sy = view.to_screen(data[:, 0], data[:, 1])
        xy = np.stack([sx - box.x, sy - box.y], axis=1).tolist()
        fade = np.clip(1.0 - (now - data[:, 3]) / self.seconds, 0.0, 1.0) ** 1.6
        rgb = hsv_to_rgb(speed_hue(data[:, 2], params), 0.85, fade) * 255.0
        colors = rgb.astype(np.int32).tolist()
        aaline = pygame.draw.aaline
        for i in range(len(xy) - 1):
            aaline(layer, colors[i + 1], xy[i], xy[i + 1], 2)

        bloom(layer, target, box.topleft)
        target.blit(layer, box.topleft, special_flags=pygame.BLEND_ADD)


def draw_pendulum(
    surface: pygame.Surface,
    view: View,
    state: np.ndarray,
    params: Params,
    tip_color,
    grabbed_bob: int | None = None,
) -> None:
    """Draw one pendulum (state of shape ``(4,)``) with antialiased rods and bobs."""
    x1, y1, x2, y2 = physics.positions(state, params)
    p0 = view.pivot
    p1 = view.to_screen(x1, y1)
    p2 = view.to_screen(x2, y2)
    r1 = view.bob_radius * params.m1 ** (1 / 3)
    r2 = view.bob_radius * params.m2 ** (1 / 3)
    rod_width = max(2, round(view.bob_radius / 4))

    pygame.draw.aaline(surface, config.ROD_COLOR, p0, p1, rod_width)
    pygame.draw.aaline(surface, config.ROD_COLOR, p1, p2, rod_width)
    pygame.draw.aacircle(surface, config.PIVOT_COLOR, p0, max(3.0, view.bob_radius * 0.45))
    pygame.draw.aacircle(surface, config.BOB1_COLOR, p1, r1)
    pygame.draw.aacircle(surface, tip_color, p2, r2)
    pygame.draw.aacircle(surface, (255, 255, 255), p2, r2 * 0.45)
    if grabbed_bob is not None:
        center, radius = (p1, r1) if grabbed_bob == 1 else (p2, r2)
        pygame.draw.aacircle(surface, (255, 255, 255), center, radius + 6, 2)


def draw_ghost(surface: pygame.Surface, view: View, state: np.ndarray, params: Params) -> None:
    """A faint outline of a pendulum (state of shape ``(4,)``): the ghost in single mode."""
    x1, y1, x2, y2 = physics.positions(state, params)
    p0, p1, p2 = view.pivot, view.to_screen(x1, y1), view.to_screen(x2, y2)
    color = (90, 100, 150)
    pygame.draw.aaline(surface, color, p0, p1, 2)
    pygame.draw.aaline(surface, color, p1, p2, 2)
    pygame.draw.aacircle(surface, color, p1, view.bob_radius * params.m1 ** (1 / 3), 2)
    pygame.draw.aacircle(surface, (150, 165, 255), p2, view.bob_radius * params.m2 ** (1 / 3), 2)


class SwarmRenderer:
    """Additive rasterizer for many pendulums at once, done in NumPy.

    Rods and bobs are sampled into points and accumulated per pixel with ``bincount``,
    so overlapping pendulums add up: a synchronized rainbow swarm glows white, and
    the colours separate as it diverges. Cost scales with N, not with draw calls.
    """

    ROD_INTENSITY = 120.0  # for up to ~100 pendulums; dimmed beyond that so overlaps don't wash out
    BOB_INTENSITY = 230.0
    PERSISTENCE = 0.6  # per-frame decay of the motion-blur buffer

    def __init__(self) -> None:
        self.motion_blur = False
        self._key = None
        self._history: np.ndarray | None = None

    def _build(self, view: View, params: Params, colors: np.ndarray) -> None:
        n = len(colors)
        k1 = max(2, math.ceil(params.L1 * view.scale))
        k2 = max(2, math.ceil(params.L2 * view.scale))
        self._t1 = (np.arange(k1) + 0.5) / k1
        self._t2 = (np.arange(k2) + 0.5) / k2
        self._bob1 = self._disc(max(2.0, view.bob_radius * 0.3))
        self._bob2 = self._disc(max(3.0, view.bob_radius * 0.55))
        template = np.concatenate(
            [
                np.full(k1 + k2, self.ROD_INTENSITY * min(1.0, math.sqrt(100.0 / n))),
                self.BOB_INTENSITY * 0.6 * self._bob1[2],
                self.BOB_INTENSITY * self._bob2[2],
            ]
        )
        self._slices = (
            slice(0, k1),
            slice(k1, k1 + k2),
            slice(k1 + k2, k1 + k2 + self._bob1[0].size),
            slice(k1 + k2 + self._bob1[0].size, template.size),
        )
        self._weights = [(colors[:, c, None] * template[None, :]).ravel() for c in range(3)]
        self._x = np.empty((n, template.size))
        self._y = np.empty((n, template.size))
        side = view.box.width
        self._acc = np.empty((side * side, 3), dtype=np.float32)
        self._surface = pygame.Surface((side, side))
        self._history = None

    @staticmethod
    def _disc(radius: float):
        r = math.ceil(radius)
        oy, ox = np.mgrid[-r : r + 1, -r : r + 1].astype(float)
        d2 = (ox * ox + oy * oy) / (radius * radius)
        inside = d2 <= 1.0
        return ox[inside], oy[inside], (1.0 - d2[inside]) ** 0.7

    def reset(self) -> None:
        self._history = None

    def draw(self, surface: pygame.Surface, view: View, state: np.ndarray, params: Params, colors: np.ndarray) -> None:
        key = (id(colors), len(colors), view.scale, view.box.size, params.L1, params.L2)
        if key != self._key:
            self._build(view, params, colors)
            self._key = key

        half = view.box.width / 2.0
        x1, y1, x2, y2 = physics.positions(state, params)
        b1x, b1y = half + x1 * view.scale, half - y1 * view.scale
        b2x, b2y = half + x2 * view.scale, half - y2 * view.scale
        X, Y = self._x, self._y
        rod1, rod2, bob1, bob2 = self._slices
        X[:, rod1] = half + self._t1 * (b1x - half)[:, None]
        Y[:, rod1] = half + self._t1 * (b1y - half)[:, None]
        X[:, rod2] = b1x[:, None] + self._t2 * (b2x - b1x)[:, None]
        Y[:, rod2] = b1y[:, None] + self._t2 * (b2y - b1y)[:, None]
        X[:, bob1] = b1x[:, None] + self._bob1[0]
        Y[:, bob1] = b1y[:, None] + self._bob1[1]
        X[:, bob2] = b2x[:, None] + self._bob2[0]
        Y[:, bob2] = b2y[:, None] + self._bob2[1]

        # Column-major pixel index, matching pygame.surfarray's (x, y) layout.
        side = view.box.width
        idx = (X.astype(np.intp) * side + Y.astype(np.intp)).ravel()
        acc = self._acc
        for c in range(3):
            acc[:, c] = np.bincount(idx, self._weights[c], minlength=side * side)

        if self.motion_blur:
            if self._history is None:
                self._history = acc.copy()
            else:
                self._history *= self.PERSISTENCE
                np.maximum(self._history, acc, out=self._history)
            acc = self._history
        else:
            self._history = None

        pixels = np.minimum(acc, 255.0).astype(np.uint8).reshape(side, side, 3)
        pygame.surfarray.blit_array(self._surface, pixels)
        bloom(self._surface, surface, view.box.topleft)
        surface.blit(self._surface, view.box.topleft, special_flags=pygame.BLEND_ADD)


def rainbow(n: int) -> np.ndarray:
    """``n`` colours from red to violet, shape ``(n, 3)`` in [0, 1]."""
    return hsv_to_rgb(np.linspace(0.0, 0.83, n), 0.9, 1.0)


def map_rect(size: tuple[int, int]) -> pygame.Rect:
    """Where the chaos map image goes on screen."""
    w, h = size
    side = max(50, min(w - 260, h - 230))
    return pygame.Rect((w - side) // 2, 90, side, side)


class MapRenderer:
    """Shows a (possibly still computing) chaos map with axes, legend and progress."""

    def __init__(self) -> None:
        self._cache_key = None
        self._image: pygame.Surface | None = None

    def draw(self, surface: pygame.Surface, cmap: ChaosMap, font: pygame.font.Font, status: list[str]) -> None:
        rect = map_rect(surface.get_size())
        key = (id(cmap), cmap.steps, rect.size)
        if key != self._cache_key:
            raw = pygame.image.frombuffer(cmap.image.tobytes(), (cmap.width, cmap.height), "RGB")
            upscale = rect.width >= cmap.width
            self._image = (pygame.transform.scale if upscale else pygame.transform.smoothscale)(raw, rect.size)
            self._cache_key = key
        surface.blit(self._image, rect)
        pygame.draw.rect(surface, config.HUD_DIM_COLOR, rect.inflate(2, 2), 1)

        dim, text = config.HUD_DIM_COLOR, config.HUD_COLOR
        for frac, label in ((0.0, "−π"), (0.5, "0"), (1.0, "π")):
            x = rect.left + frac * rect.width
            pygame.draw.line(surface, dim, (x, rect.bottom + 1), (x, rect.bottom + 6))
            blit_text(surface, font, label, (x, rect.bottom + 8), dim, anchor="midtop")
            y = rect.bottom - frac * rect.height
            pygame.draw.line(surface, dim, (rect.left - 6, y), (rect.left - 1, y))
            blit_text(surface, font, label, (rect.left - 9, y), dim, anchor="midright")
        blit_text(surface, font, "θ₁", (rect.centerx, rect.bottom + 26), text, anchor="midtop")
        blit_text(surface, font, "θ₂", (rect.left - 36, rect.centery), text, anchor="midright")

        # Colour legend: flip time, log scale.
        bar = pygame.Rect(rect.right + 30, rect.top, 14, rect.height)
        s = np.linspace(0.0, 1.0, bar.height)
        unit = cmap.time_unit
        times = unit * np.expm1(s * np.log1p(cmap.t_max / unit))
        column = flip_time_colors(times, cmap.t_max, unit)
        legend = pygame.surfarray.make_surface(np.repeat(column[None, :, :], bar.width, axis=0))
        surface.blit(legend, bar)
        for frac in (0.0, 0.5, 1.0):
            t = unit * math.expm1(frac * math.log1p(cmap.t_max / unit))
            blit_text(surface, font, f"{t:.3g} s", (bar.right + 6, bar.top + frac * (bar.height - 1)), dim, anchor="midleft")
        blit_text(surface, font, "flip time", (bar.centerx, bar.top - 8), dim, anchor="midbottom")

        # Progress bar and status lines.
        prog = pygame.Rect(rect.left, rect.bottom + 52, rect.width, 5)
        pygame.draw.rect(surface, (35, 36, 50), prog)
        pygame.draw.rect(surface, (255, 170, 70), (prog.x, prog.y, round(prog.width * cmap.progress), prog.height))
        for i, line in enumerate(status):
            blit_text(surface, font, line, (rect.centerx, prog.bottom + 8 + i * font.get_linesize()), text, anchor="midtop")


def blit_text(surface, font, text, pos, color, anchor="topleft") -> pygame.Rect:
    image = font.render(text, True, color)
    rect = image.get_rect(**{anchor: (round(pos[0]), round(pos[1]))})
    surface.blit(image, rect)
    return rect


def draw_panel(surface: pygame.Surface, font: pygame.font.Font, lines: list[tuple[str, tuple]], pos) -> None:
    """Text lines on a translucent dark panel."""
    images = [font.render(text, True, color) for text, color in lines]
    pad, gap = 10, 3
    width = max(img.get_width() for img in images) + 2 * pad
    height = sum(img.get_height() for img in images) + gap * (len(images) - 1) + 2 * pad
    panel = pygame.Surface((width, height), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 140))
    surface.blit(panel, pos)
    y = pos[1] + pad
    for img in images:
        surface.blit(img, (pos[0] + pad, y))
        y += img.get_height() + gap


# ---------------------------------------------------------------------- measurement panels

PLOT_BACKGROUND = (0, 0, 0, 150)
PLOT_AXIS = (70, 74, 92)
PLOT_LINE = (255, 170, 70)
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _plot_frame(surface: pygame.Surface, font: pygame.font.Font, rect: pygame.Rect, title: str) -> pygame.Rect:
    """Translucent panel with a title; returns the area left for the plot."""
    panel = pygame.Surface(rect.size, pygame.SRCALPHA)
    panel.fill(PLOT_BACKGROUND)
    surface.blit(panel, rect)
    blit_text(surface, font, title, (rect.x + 10, rect.y + 8), config.HUD_COLOR)
    line = font.get_linesize()
    return pygame.Rect(rect.x + 44, rect.y + 14 + line, rect.width - 56, rect.height - 44 - 2 * line)


def draw_divergence(surface, font, rect: pygame.Rect, times, log_spread, fit, t_max: float) -> None:
    """How far apart the butterfly swarm has drifted over time, on a log scale, with the
    fitted exponential growth (a straight line on this scale) and its rate."""
    lo, hi = -5.0, 1.0
    plot = _plot_frame(surface, font, rect, "butterfly: how far apart")

    def to_px(t, y):
        return plot.left + plot.width * t / t_max, plot.bottom - plot.height * (np.clip(y, lo, hi) - lo) / (hi - lo)

    for decade in range(int(lo), int(hi) + 1, 2):
        _, y = to_px(0, decade)
        pygame.draw.line(surface, PLOT_AXIS, (plot.left, y), (plot.right, y))
        blit_text(surface, font, f"10{str(decade).translate(SUPERSCRIPT)}", (plot.left - 6, y), config.HUD_DIM_COLOR, anchor="midright")
    pygame.draw.rect(surface, PLOT_AXIS, plot, 1)
    blit_text(surface, font, f"{t_max:g} s", (plot.right, plot.bottom + 4), config.HUD_DIM_COLOR, anchor="topright")

    if fit is not None:
        rate, intercept = fit
        slope = rate / math.log(10.0)
        t_hit = min(t_max, (hi - intercept) / slope)
        pygame.draw.line(surface, config.HUD_DIM_COLOR, to_px(0, intercept), to_px(t_hit, intercept + slope * t_hit))
    if len(times) >= 2:
        x, y = to_px(np.asarray(times), np.asarray(log_spread))
        pygame.draw.aalines(surface, PLOT_LINE, False, np.stack([x, y], axis=1).tolist())

    if fit is not None:
        text, color = f"λ ≈ {fit[0]:.2f}/s · gap ×10 every {math.log(10.0) / fit[0]:.1f} s", PLOT_LINE
    elif len(times) and times[-1] > 6.0:
        text, color = "gap not growing: not chaotic", config.HUD_COLOR
    else:
        text, color = "measuring…", config.HUD_DIM_COLOR
    blit_text(surface, font, text, (rect.x + 10, rect.bottom - 8), color, anchor="bottomleft")


class SectionPlot:
    """The Poincaré section as a panel. Dots pile up run after run, one colour per run."""

    MAX_POINTS = 50_000

    def __init__(self) -> None:
        self.points: list[tuple[float, float, tuple]] = []  # θ2, ω2, colour
        self._surface: pygame.Surface | None = None
        self._key = None
        self._drawn = 0

    def clear(self) -> None:
        self.points.clear()
        self._key = None

    def add(self, theta2: float, omega2: float, color) -> None:
        if len(self.points) < self.MAX_POINTS:
            self.points.append((theta2, omega2, color))

    def draw(self, surface, font, rect: pygame.Rect, omega_max: float) -> None:
        plot = _plot_frame(surface, font, rect, "phase space (Poincaré section)")
        blit_text(surface, font, "a dot each time the inner arm", (rect.x + 10, rect.y + 8 + font.get_linesize()), config.HUD_DIM_COLOR)
        blit_text(surface, font, "swings through the bottom", (rect.x + 10, rect.y + 8 + 2 * font.get_linesize()), config.HUD_DIM_COLOR)
        plot = pygame.Rect(plot.x, plot.y + 2 * font.get_linesize(), plot.width, plot.height - 2 * font.get_linesize())
        key = (plot.size, omega_max)
        if key != self._key:  # new size or scale: redraw every dot
            self._surface = pygame.Surface(plot.size, pygame.SRCALPHA)
            self._key, self._drawn = key, 0
        w, h = plot.size
        for theta2, omega2, color in self.points[self._drawn :]:
            if abs(omega2) < omega_max:
                x = (theta2 + math.pi) / (2 * math.pi) * (w - 1)
                y = (1.0 - (omega2 + omega_max) / (2 * omega_max)) * (h - 1)
                self._surface.set_at((round(x), round(y)), color)
        self._drawn = len(self.points)

        pygame.draw.line(surface, PLOT_AXIS, (plot.centerx, plot.top), (plot.centerx, plot.bottom))
        pygame.draw.line(surface, PLOT_AXIS, (plot.left, plot.centery), (plot.right, plot.centery))
        surface.blit(self._surface, plot)
        pygame.draw.rect(surface, PLOT_AXIS, plot, 1)
        dim = config.HUD_DIM_COLOR
        blit_text(surface, font, "−π", (plot.left, plot.bottom + 3), dim, anchor="topleft")
        blit_text(surface, font, "θ₂", (plot.centerx, plot.bottom + 3), dim, anchor="midtop")
        blit_text(surface, font, "π", (plot.right, plot.bottom + 3), dim, anchor="topright")
        blit_text(surface, font, "ω₂", (plot.left - 6, plot.centery), dim, anchor="midright")
        hint = f"{len(self.points):,} dots · curves: calm, spray: chaos"
        blit_text(surface, font, hint, (rect.x + 10, rect.bottom - 8), dim, anchor="bottomleft")
