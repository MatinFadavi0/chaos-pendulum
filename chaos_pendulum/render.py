"""Drawing: pendulums, fading trails, the butterfly swarm, the chaos map, and the HUD."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pygame

from chaos_pendulum import config, drawing, physics
from chaos_pendulum.chaos_map import ChaosMap, flip_time_colors
from chaos_pendulum.music import MusicFrame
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
        reach_px = 0.4 * min(w, h)
        self.place(size, (w / 2.0, 0.45 * h), reach_px / (params.L1 + params.L2), params.L1 + params.L2)

    def place(self, size: tuple[int, int], pivot, scale: float, length: float, bob_radius: float | None = None) -> None:
        """Hang a pendulum ``length`` metres long (both arms) at ``pivot``, ``scale`` px per metre."""
        self.size = size
        self.pivot = pivot
        self.scale = scale
        self.reach = length * scale
        self.bob_radius = bob_radius or max(4.0, 0.034 * self.reach)
        # Square around the pivot that contains every reachable bob, used for offscreen layers.
        half = math.ceil(self.reach + 1.3 * self.bob_radius + 4)
        self.box = pygame.Rect(round(pivot[0]) - half, round(pivot[1]) - half, 2 * half, 2 * half)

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
    """Recent path of the second bob, fading with age and coloured by speed.

    Each point also remembers a hue offset (music mode shifts it on every beat), so the
    trail keeps a record of the colour changes.
    """

    def __init__(self, seconds: float, dt: float) -> None:
        self.seconds = seconds
        self.points: deque[tuple[float, float, float, float, float]] = deque(maxlen=int(seconds / dt) + 8)
        self._surface: pygame.Surface | None = None

    def clear(self) -> None:
        self.points.clear()

    def push(self, x: float, y: float, speed: float, t: float, hue: float = 0.0) -> None:
        self.points.append((x, y, speed, t, hue))

    def draw(
        self, target: pygame.Surface, view: View, params: Params, now: float, head=None, gain: float = 1.0, hue: float | None = None
    ) -> None:
        """Draw the trail; ``head`` = ``(x, y, speed, hue)`` extends it to the bob as rendered.
        A ``hue`` paints it all in that colour instead of colouring it by speed."""
        while self.points and self.points[0][3] < now - self.seconds:
            self.points.popleft()
        pts = list(self.points)
        if head is not None:
            x, y, speed, head_hue = head
            pts.append((x, y, speed, now, head_hue))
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
        value = np.minimum(fade * gain, 1.0)
        hues = speed_hue(data[:, 2], params) + data[:, 4] if hue is None else np.full(len(data), hue)
        rgb = hsv_to_rgb(hues, 0.85, value) * 255.0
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
    tip_scale: float = 1.0,
) -> None:
    """Draw one pendulum (state of shape ``(4,)``) with antialiased rods and bobs."""
    x1, y1, x2, y2 = physics.positions(state, params)
    p0 = view.pivot
    p1 = view.to_screen(x1, y1)
    p2 = view.to_screen(x2, y2)
    r1 = view.bob_radius * params.m1 ** (1 / 3)
    r2 = view.bob_radius * params.m2 ** (1 / 3) * tip_scale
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

    def draw(
        self, surface: pygame.Surface, view: View, state: np.ndarray, params: Params, colors: np.ndarray, gain: float = 1.0
    ) -> None:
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

        pixels = np.minimum(acc * gain if gain != 1.0 else acc, 255.0).astype(np.uint8).reshape(side, side, 3)
        pygame.surfarray.blit_array(self._surface, pixels)
        bloom(self._surface, surface, view.box.topleft)
        surface.blit(self._surface, view.box.topleft, special_flags=pygame.BLEND_ADD)


class MusicFX:
    """Music-mode decorations, drawn under the pendulum on one glowing layer.

    A bass glow behind the pivot, and on every beat a burst of sparks thrown off the tip. ``hue`` drifts with the music and jumps on each beat; the app tints the trail
    and tip with it.
    """

    MAX_SPARKS = 800

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        self.rng = rng or np.random.default_rng()
        self._layer: pygame.Surface | None = None
        self._glow: pygame.Surface | None = None
        self.reset()

    def reset(self) -> None:
        self.hue = 0.0
        self.level = 0.0
        self.bass = 0.0
        self.flash = 0.0  # jumps to the beat strength on a beat, then fades
        self.sparks = np.zeros((0, 7))  # rows: x, y, vx, vy, age, life, hue

    def update(self, frame: MusicFrame, dt: float, tip=None, tip_velocity=(0.0, 0.0)) -> None:
        """Advance ``dt`` real seconds. On a beat, ``tip`` (a screen point, moving at
        ``tip_velocity`` px/s) throws off a burst of sparks."""
        self.level = frame.level
        self.bass = frame.bass
        self.flash *= math.exp(-dt / 0.2)
        self.hue = (self.hue + dt * (0.01 + 0.04 * frame.level)) % 1.0

        if frame.beat > 0 and tip is not None:
            strength = frame.beat
            self.hue = (self.hue + 0.05 + 0.1 * strength) % 1.0
            self.flash = max(self.flash, strength)
            self.hit(tip, tip_velocity, strength, self.hue)

        sparks = self.sparks
        if len(sparks):
            sparks[:, 4] += dt
            sparks = sparks[sparks[:, 4] < sparks[:, 5]]
            sparks[:, 2:4] *= math.exp(-2.2 * dt)  # air drag
            sparks[:, 3] += 380.0 * dt  # gravity (screen y points down)
            sparks[:, 0:2] += sparks[:, 2:4] * dt
            self.sparks = sparks

    def hit(self, tip, tip_velocity, strength: float, hue: float) -> None:
        """A burst of sparks thrown off ``tip``, in ``hue``."""
        n = int(20 + 50 * strength)
        angle = self.rng.uniform(0.0, 2.0 * math.pi, n)
        speed = self.rng.uniform(120.0, 520.0, n) * (0.5 + 0.5 * strength)
        new = np.empty((n, 7))
        new[:, 0], new[:, 1] = tip
        new[:, 2] = 0.35 * tip_velocity[0] + speed * np.cos(angle)
        new[:, 3] = 0.35 * tip_velocity[1] + speed * np.sin(angle)
        new[:, 4] = 0.0
        new[:, 5] = self.rng.uniform(0.35, 0.95, n)
        new[:, 6] = hue + self.rng.uniform(-0.06, 0.06, n)
        self.sparks = np.concatenate([self.sparks, new])[-self.MAX_SPARKS :]

    def draw(self, surface: pygame.Surface, view: View | None) -> None:
        """Draw the sparks, and the bass glow behind ``view``'s pivot if given."""
        size = surface.get_size()
        if self._layer is None or self._layer.get_size() != size:
            self._layer = pygame.Surface(size)
        layer = self._layer
        layer.fill((0, 0, 0))
        if view is not None:
            self._draw_glow(surface, view)
        self._draw_sparks(layer)
        bloom(layer, surface, (0, 0))
        bloom(layer, surface, (0, 0), factor=12)  # a second, wider glow
        surface.blit(layer, (0, 0), special_flags=pygame.BLEND_ADD)

    def _draw_glow(self, surface: pygame.Surface, view: View) -> None:
        """Soft light behind the pivot that swells with the bass and flashes on beats."""
        strength = min(1.0, 0.6 * self.bass + 0.5 * self.flash)
        if strength < 0.02:
            return
        radius = round(1.15 * view.reach)
        if self._glow is None or self._glow.get_width() != 2 * radius:
            o = np.arange(2 * radius) - radius + 0.5
            d2 = (o[:, None] ** 2 + o[None, :] ** 2) / radius**2
            g = (255.0 * np.clip(1.0 - d2, 0.0, 1.0) ** 2.5).astype(np.uint8)
            self._glow = pygame.surfarray.make_surface(np.repeat(g[..., None], 3, axis=2))
        tint = hsv_to_rgb(self.hue, 0.7, 0.3 * strength) * 255.0
        glow = self._glow.copy()
        glow.fill(tuple(int(c) for c in tint), special_flags=pygame.BLEND_MULT)
        surface.blit(glow, glow.get_rect(center=(round(view.pivot[0]), round(view.pivot[1]))), special_flags=pygame.BLEND_ADD)

    def _draw_sparks(self, layer: pygame.Surface) -> None:
        sparks = self.sparks
        if not len(sparks):
            return
        fade = (1.0 - sparks[:, 4] / sparks[:, 5]) ** 1.5
        colors = (hsv_to_rgb(sparks[:, 6], 0.3, fade) * 255.0).astype(int).tolist()
        heads = sparks[:, 0:2]
        tails = heads - sparks[:, 2:4] * 0.045  # streaks along the motion
        for color, tail, head in zip(colors, tails.tolist(), heads.tolist()):
            pygame.draw.aaline(layer, color, tail, head, 2)


def text_lines(lines: list[tuple[str, float]]) -> list[tuple[np.ndarray, tuple[float, float]]]:
    """Render ``(text, relative size)`` lines, centred under each other, as masks for
    ``drawing.FourierDrawing.from_lines``."""
    out, y = [], 0.0
    for text, size in lines:
        font = pygame.font.SysFont("dejavusans,freesans,sans", round(110 * size), bold=True)
        image = font.render(text, True, (255, 255, 255), (0, 0, 0))
        out.append((pygame.surfarray.array_red(image).T > 127, (-image.get_width() / 2, y)))
        y += image.get_height() * 1.05
    return out


class Portrait:
    """A long exposure of one song: every tip's path while it played, never fading, so the
    light builds up where the pendulums kept coming back. ``image`` makes it a picture.

    Paths are summed per pixel in floating point (bilinear splats, so lines are smooth) and
    only turned into colours at the end, with an exposure set from the brightest spots.
    """

    MAX_STEP = 150.0  # px; a longer jump between two points is a reset, not motion, so it isn't drawn

    def __init__(self, size: tuple[int, int]) -> None:
        self.clear(size)

    def clear(self, size: tuple[int, int]) -> None:
        w, h = size
        self.size = size
        self.light = np.zeros((h * w, 3), np.float32)
        self.last: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # each pen's last point and colour
        self.seconds = 0.0  # how long it has been exposed

    def lift(self) -> None:
        """Start every pen's next line afresh (after a reset), instead of joining it on."""
        self.last.clear()

    def add(self, pen: int, xy: np.ndarray, rgb: np.ndarray) -> None:
        """Continue pen ``pen``'s path through screen points ``xy`` ``(n, 2)``, in colours ``rgb`` ``(n, 3)`` 0..1."""
        if pen in self.last:
            xy = np.vstack([self.last[pen][0], xy])
            rgb = np.vstack([self.last[pen][1], rgb])
        self.last[pen] = (xy[-1:], rgb[-1:])
        if len(xy) < 2:
            return
        # Sample every segment about once per pixel.
        lengths = np.hypot(*np.diff(xy, axis=0).T)
        steps = np.where(lengths > self.MAX_STEP, 0, np.maximum(1, np.ceil(lengths))).astype(int)
        segment = np.repeat(np.arange(len(lengths)), steps)
        if segment.size == 0:
            return
        frac = (np.arange(segment.size) - np.repeat(np.cumsum(steps) - steps, steps)) / np.repeat(steps, steps)
        points = xy[segment] + (xy[segment + 1] - xy[segment]) * frac[:, None]
        colors = rgb[segment + 1]

        w, h = self.size
        x0 = np.floor(points[:, 0]).astype(int)
        y0 = np.floor(points[:, 1]).astype(int)
        fx = points[:, 0] - x0
        fy = points[:, 1] - y0
        for dx, dy, weight in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            x, y = x0 + dx, y0 + dy
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            np.add.at(self.light, y[inside] * w + x[inside], colors[inside] * weight[inside, None])

    def image(self, title: str, subtitle: str) -> pygame.Surface:
        """The exposure developed into a picture, with the song's name along the bottom."""
        w, h = self.size
        light = self.light.reshape(h, w, 3)
        lit = light.max(axis=2)
        lit = lit[lit > 0]
        exposure = np.percentile(lit, 99) / 2.0 if lit.size else 1.0  # brightest 1 % → ~86 % white
        rgb = (255.0 * (1.0 - np.exp(-light / exposure))).astype(np.uint8)
        exposed = pygame.surfarray.make_surface(np.ascontiguousarray(rgb.transpose(1, 0, 2)))
        picture = make_background(self.size)
        bloom(exposed, picture, (0, 0))
        picture.blit(exposed, (0, 0), special_flags=pygame.BLEND_ADD)
        big = pygame.font.SysFont("dejavusans,freesans,sans", max(18, h // 26), bold=True)
        small = pygame.font.SysFont("dejavusans,freesans,sans", max(12, h // 50))
        blit_text(picture, big, title, (w / 2, h - h // 12), config.HUD_COLOR, anchor="midbottom")
        blit_text(picture, small, subtitle, (w / 2, h - h // 12 + 6), config.HUD_DIM_COLOR, anchor="midtop")
        return picture


class DrawingRenderer:
    """Draws the drawing machine: glowing ink, and the chain of arms that lays it down.

    The ink lives on its own layer, which is only added to as the pen moves and is shown
    with bloom like a neon sign. The arms go over it: orbit circles round the biggest arms,
    pendulum bobs at their ends, rods along the whole chain, and a bright pen at the tip.
    """

    CIRCLES = 60  # orbit circles round the biggest arms
    BOBS = 14  # ... and pendulum bobs at the ends of the biggest

    def __init__(self) -> None:
        self._layer: pygame.Surface | None = None
        self._generation = None
        self._geometry = None

    def draw(self, surface: pygame.Surface, view: View, machine: drawing.Machine, span, color, pulse: float = 0.0) -> None:
        """``span`` is what ``machine.advance`` returned this frame; ``pulse`` (0..1) brightens the arms."""
        origin = complex(*view.pivot)
        geometry = (surface.get_size(), view.pivot, view.reach)
        if self._geometry != geometry:  # resized: redo the ink drawn so far at the new scale
            self._layer = pygame.Surface(surface.get_size())
            self._geometry = geometry
            if self._generation == machine.generation and machine.phase != "morph":
                self._ink(machine.drawing, (0, round(machine.progress * drawing.FINE)), origin, view.reach, color)
        if self._generation != machine.generation:  # a new drawing starts on clean paper
            self._layer.fill((0, 0, 0))
            self._generation = machine.generation
        if span is not None:
            self._ink(machine.drawing, span, origin, view.reach, color)
        if machine.phase == "morph":
            keep = round(255 * (1.0 - 0.12))  # fade a little every frame
            self._layer.fill((keep, keep, keep), special_flags=pygame.BLEND_MULT)
        bloom(self._layer, surface, (0, 0))
        surface.blit(self._layer, (0, 0), special_flags=pygame.BLEND_ADD)
        self._arms(surface, machine, origin, view.reach, color, pulse)

    def _ink(self, d: drawing.FourierDrawing, span, origin: complex, scale: float, color) -> None:
        """Ink ``span`` of the curve in ``color``."""
        i0, i1 = span
        if i1 <= i0:
            return
        steps = np.arange(i0, i1 + 1) % drawing.FINE
        points = origin + d.curve[steps] * scale
        xy = np.stack([points.real, points.imag], axis=1)
        down = d.ink[steps].copy()
        down[0] = False  # segment k runs from point k−1 to k; there's no segment into point 0
        # Each unbroken pen-down run as one polyline, so the joints have no gaps.
        edges = np.flatnonzero(np.diff(np.r_[0, down.astype(np.int8), 0]))
        for first, last in zip(edges[::2], edges[1::2]):
            run = xy[first - 1 : last].tolist()
            pygame.draw.lines(self._layer, color, False, run, 3)
            pygame.draw.aalines(self._layer, color, False, run)

    def _arms(self, surface, machine: drawing.Machine, origin: complex, scale: float, color, pulse: float) -> None:
        joints = origin + drawing.arms(machine.coefficients, machine.t) * scale
        xy = np.stack([joints.real, joints.imag], axis=1)
        radii = np.abs(machine.coefficients) * scale
        biggest = np.argsort(radii)[::-1]
        level = 0.55 + 0.45 * pulse
        circle = tuple(round(c * (0.25 + 0.5 * pulse)) for c in (70, 90, 140))
        for i in biggest[: self.CIRCLES]:
            if radii[i] >= 3.0:
                pygame.draw.aacircle(surface, circle, xy[i], radii[i], 1)
        rod = tuple(round(c * level) for c in config.ROD_COLOR)
        pygame.draw.aalines(surface, rod, False, xy.tolist())
        for rank, i in enumerate(biggest[: self.BOBS]):
            if radii[i] >= 3.0:
                pygame.draw.aacircle(surface, config.BOB1_COLOR, xy[i + 1], max(2.0, 5.0 - 0.25 * rank))
        pygame.draw.aacircle(surface, config.PIVOT_COLOR, xy[0], 5.0)
        pygame.draw.aacircle(surface, color, xy[-1], 6.0)
        pygame.draw.aacircle(surface, (255, 255, 255), xy[-1], 2.5)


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
