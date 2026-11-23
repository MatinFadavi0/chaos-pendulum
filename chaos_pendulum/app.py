"""Main loop, input handling and modes.

Everything that can change the simulation arrives as an event from ``chaos_pendulum.events``.
The mouse and keyboard are just one source (``PygameInput``); other sources, such as a hand
tracker, either call ``App.post`` from any thread or are passed in as polled sources::

    app = App(Config())
    threading.Thread(target=tracker_loop, args=(app.post,), daemon=True).start()
    app.run()
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from pathlib import Path
from typing import Iterable

import numpy as np
import pygame

from chaos_pendulum import analysis, config, physics, render
from chaos_pendulum.chain import Chain
from chaos_pendulum.chaos_map import ChaosMap, save_png
from chaos_pendulum.config import GRAVITY_PRESETS, HUD_COLOR, HUD_DIM_COLOR, SPEED_PRESETS, Config
from chaos_pendulum.events import Action, Event, EventQueue, Grab, InputSource, Move, Release, SpawnButterfly


class Mode(Enum):
    SINGLE = auto()
    BUTTERFLY = auto()
    MAP = auto()
    CHAIN = auto()


class PygameInput:
    """Translates pygame mouse/keyboard events into app events."""

    # (key typed, physical key, action). Keys go by what the layout types, so they follow
    # the labels on Latin layouts (AZERTY, Dvorak, …). On layouts for other scripts the
    # letters type something else (with Persian, the B key types "ذ"), so then the key's
    # position on a US keyboard decides instead.
    BINDINGS = (
        (pygame.K_SPACE, pygame.KSCAN_SPACE, Action.PAUSE),
        (pygame.K_r, pygame.KSCAN_R, Action.RESET),
        (pygame.K_t, pygame.KSCAN_T, Action.TOGGLE_TRAIL),
        (pygame.K_PLUS, None, Action.FASTER),
        (pygame.K_EQUALS, pygame.KSCAN_EQUALS, Action.FASTER),
        (pygame.K_KP_PLUS, pygame.KSCAN_KP_PLUS, Action.FASTER),
        (pygame.K_MINUS, pygame.KSCAN_MINUS, Action.SLOWER),
        (pygame.K_KP_MINUS, pygame.KSCAN_KP_MINUS, Action.SLOWER),
        (pygame.K_g, pygame.KSCAN_G, Action.NEXT_GRAVITY),
        (pygame.K_s, pygame.KSCAN_S, Action.SCREENSHOT),
        (pygame.K_h, pygame.KSCAN_H, Action.TOGGLE_HUD),
        (pygame.K_b, pygame.KSCAN_B, Action.TOGGLE_BUTTERFLY),
        (pygame.K_m, pygame.KSCAN_M, Action.TOGGLE_MAP),
        (pygame.K_1, pygame.KSCAN_1, Action.SINGLE),
        (pygame.K_p, pygame.KSCAN_P, Action.TOGGLE_PLOTS),
        (pygame.K_c, pygame.KSCAN_C, Action.CLEAR_PLOT),
        (pygame.K_o, pygame.KSCAN_O, Action.TOGGLE_GHOST),
        (pygame.K_n, pygame.KSCAN_N, Action.TOGGLE_CHAIN),
        (pygame.K_RIGHTBRACKET, pygame.KSCAN_RIGHTBRACKET, Action.MORE_LINKS),
        (pygame.K_LEFTBRACKET, pygame.KSCAN_LEFTBRACKET, Action.FEWER_LINKS),
        (pygame.K_ESCAPE, pygame.KSCAN_ESCAPE, Action.QUIT),
    )
    KEYS = {key: action for key, _, action in BINDINGS}
    SCANCODES = {scancode: action for _, scancode, action in BINDINGS if scancode is not None}

    def translate(self, ev: pygame.event.Event, size: tuple[int, int]) -> list[Event]:
        w, h = size
        if ev.type == pygame.QUIT:
            return [Action.QUIT]
        if ev.type == pygame.KEYDOWN:
            action = self.KEYS.get(ev.key)
            if action is None and ev.key >= 0x80:  # typed a non-ASCII letter: go by position
                action = self.SCANCODES.get(ev.scancode)
            return [action] if action is not None else []
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            return [Grab(ev.pos[0] / w, ev.pos[1] / h)]
        if ev.type == pygame.MOUSEMOTION:
            return [Move(ev.pos[0] / w, ev.pos[1] / h)]
        if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            return [Release()]
        return []


@dataclass
class Drag:
    """A bob being held. Angles are those of the reference pendulum."""

    bob: int  # 1 or 2
    target: tuple[float, float]  # world coordinates
    theta1: float
    theta2: float
    history: deque = field(default_factory=lambda: deque(maxlen=32))  # (wall time, θ1, θ2)


class App:
    FLING_WINDOW = 0.08  # seconds of drag history used to estimate release velocity
    MAP_FRAME_BUDGET = 0.02  # seconds of chaos-map computation per frame

    def __init__(self, config: Config | None = None, sources: Iterable[InputSource] = ()) -> None:
        self.cfg = config or Config()
        pygame.init()
        pygame.display.set_caption("Chaos Pendulum")
        self.screen = pygame.display.set_mode((self.cfg.width, self.cfg.height), pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("dejavusansmono,liberationmono,monospace", 15)

        self.external = EventQueue()
        self.sources: list[InputSource] = [self.external, *sources]
        self.pygame_input = PygameInput()
        self.rng = np.random.default_rng(self.cfg.seed)

        self.params = self.cfg.params
        self.gravity_index = next((i for i, (_, g) in enumerate(GRAVITY_PRESETS) if g == self.params.g), -1)
        self.speed_index = SPEED_PRESETS.index(1.0)
        self.view = render.View(self.screen.get_size(), self.params)
        self.background = render.make_background(self.screen.get_size())
        self.trail = render.Trail(self.cfg.trail_seconds, self.cfg.dt)
        self.swarm = render.SwarmRenderer()
        self.map_renderer = render.MapRenderer()

        self.running = True
        self.paused = False
        self.show_trail = True
        self.show_hud = True
        self.mode = Mode.SINGLE
        self.drag: Drag | None = None
        self.pointer: tuple[float, float] | None = None  # last known pointer, normalized
        self.chaos_map: ChaosMap | None = None
        self.map_saved_to: Path | None = None
        self.mode_before_map = Mode.SINGLE
        self.toast: tuple[str, float] | None = None
        self.screenshot_pending = False

        # Measurement panels: the phase-space section (single) and the swarm's spread (butterfly).
        self.show_plots = True
        self.section = render.SectionPlot()
        self.runs = 0  # each new run gets its own colour of dots
        self.spread_t0 = 0.0  # simulated time the butterfly measurement started
        self.spread: tuple[list[float], list[float]] = ([], [])  # (seconds, log10 spread)
        self.spread_fit: tuple[float, float] | None = None
        self.spread_window = self.SPREAD_SECONDS
        self.probe: np.ndarray | None = None  # the current run, simulated ahead to fill in the section
        self.probe_dots = 0

        # Ghost: a second pendulum one millionth of a radian away, to show prediction failing.
        self.show_ghost = True
        self.ghost: np.ndarray | None = None
        self.ghost_prev: np.ndarray | None = None
        self.ghost_t0 = 0.0
        self.ghost_split: float | None = None  # seconds until the two tips were visibly apart

        # Chain mode: N pendulums hanging from each other.
        self.chain: Chain | None = None
        self.chain_links = 5
        self.chain_trail = render.Trail(self.cfg.trail_seconds, self.cfg.dt)
        self.chain_energy0 = 0.0
        self.mode_before_chain = Mode.SINGLE

        self.wall_time = 0.0  # real seconds since start
        self.anim_time = 0.0  # simulated seconds, also advances while dragging
        self.accumulator = 0.0
        self._set_single(physics.make_state(*self.cfg.start_angles))

    # ------------------------------------------------------------------ public API

    def post(self, event: Event) -> None:
        """Queue an event from any thread; it is handled at the start of the next frame."""
        self.external.post(event)

    def run(self) -> None:
        while self.running:
            self.frame(self.clock.tick(self.cfg.fps) / 1000.0)
        pygame.quit()

    def frame(self, frame_dt: float) -> None:
        """Process input, advance the simulation by ``frame_dt`` real seconds, and draw."""
        self.process_input()
        self.update(min(frame_dt, 0.1))
        self.draw()
        if self.screenshot_pending:
            self.screenshot_pending = False
            self._save_screenshot()
        pygame.display.flip()

    def process_input(self) -> None:
        for pg_event in pygame.event.get():
            if pg_event.type == pygame.VIDEORESIZE:
                self._layout()
            for event in self.pygame_input.translate(pg_event, self.screen.get_size()):
                self.handle(event)
        for source in self.sources:
            for event in source.poll():
                self.handle(event)

    def handle(self, event: Event) -> None:
        match event:
            case Grab(x, y):
                self.pointer = (x, y)
                self._grab(x, y)
            case Move(x, y):
                self.pointer = (x, y)
                if self.drag is not None:
                    self.drag.target = self.view.to_world(*self._to_pixels(x, y))
            case Release():
                self._release()
            case SpawnButterfly(n):
                self._spawn_butterfly(n or self.cfg.butterfly_n)
            case Action.PAUSE:
                self.paused = not self.paused
            case Action.RESET:
                self._reset()
            case Action.TOGGLE_TRAIL:
                if self.mode is Mode.BUTTERFLY:
                    self.swarm.motion_blur = not self.swarm.motion_blur
                else:
                    self.show_trail = not self.show_trail
                    self.trail.clear()
            case Action.FASTER:
                self.speed_index = min(self.speed_index + 1, len(SPEED_PRESETS) - 1)
            case Action.SLOWER:
                self.speed_index = max(self.speed_index - 1, 0)
            case Action.NEXT_GRAVITY:
                self.gravity_index = (self.gravity_index + 1) % len(GRAVITY_PRESETS)
                self.params = replace(self.params, g=GRAVITY_PRESETS[self.gravity_index][1])
                self.energy0 = physics.energy(self.state, self.params)
                self.section.clear()  # a different gravity is a different system
                self._new_run()
                if self.mode is Mode.MAP:
                    self._start_map()
            case Action.TOGGLE_PLOTS:
                self.show_plots = not self.show_plots
            case Action.TOGGLE_GHOST:
                self.show_ghost = not self.show_ghost
            case Action.TOGGLE_CHAIN:
                if self.mode is Mode.CHAIN:
                    self.mode = self.mode_before_chain
                else:
                    self.drag = None
                    self.mode_before_chain = self.mode
                    self.mode = Mode.CHAIN
                    if self.chain is None:
                        self._start_chain()
            case Action.MORE_LINKS | Action.FEWER_LINKS if self.mode is Mode.CHAIN:
                step = 1 if event is Action.MORE_LINKS else -1
                self.chain_links = int(np.clip(self.chain_links + step, 2, self.MAX_LINKS))
                self._start_chain()
            case Action.CLEAR_PLOT:
                self.section.clear()
                self._new_run()
            case Action.SCREENSHOT:
                self.screenshot_pending = True
            case Action.TOGGLE_HUD:
                self.show_hud = not self.show_hud
            case Action.TOGGLE_BUTTERFLY:
                if self.mode is Mode.BUTTERFLY:
                    self._set_single(self.state[:, self.ref])
                else:
                    self._spawn_butterfly(self.cfg.butterfly_n)
            case Action.TOGGLE_MAP:
                if self.mode is Mode.MAP:
                    self.mode = self.mode_before_map
                else:
                    self._enter_map()
            case Action.SINGLE:
                if self.mode is not Mode.SINGLE:
                    self._set_single(self.state[:, self.ref])
            case Action.QUIT:
                self.running = False

    # ------------------------------------------------------------------ modes

    @property
    def n(self) -> int:
        return self.state.shape[1]

    @property
    def ref(self) -> int:
        """Index of the reference pendulum (the unperturbed one in butterfly mode)."""
        return self.n // 2

    def _load(self, state: np.ndarray, offsets: np.ndarray) -> None:
        self.state = state
        self.prev_state = state.copy()
        self.offsets = offsets
        self.accumulator = 0.0
        self.energy0 = physics.energy(state, self.params)
        self.trail.clear()
        self.swarm.reset()
        self._new_run()

    def _set_single(self, state: np.ndarray) -> None:
        self.mode = Mode.SINGLE
        self.colors = None
        self._load(state.reshape(4, 1).copy(), np.zeros((4, 1)))

    def _spawn_butterfly(self, n: int) -> None:
        if self.drag is not None:
            base = physics.make_state(self.drag.theta1, self.drag.theta2)
        else:
            base = physics.make_state(*self._random_angles())
        offsets = np.zeros((4, n))
        offsets[0] = (np.arange(n) - n // 2) * self.cfg.butterfly_epsilon
        self.mode = Mode.BUTTERFLY
        self.colors = render.rainbow(n)
        self._load(base[:, None] + offsets, offsets)

    def _random_angles(self) -> tuple[float, float]:
        """A random start from rest with enough energy to flip, so the motion is chaotic."""
        threshold = physics.flip_energy_threshold(self.params) + 0.1 * physics.energy_scale(self.params)
        while True:
            theta1, theta2 = self.rng.uniform(-3.0, 3.0, size=2)
            if physics.energy(physics.make_state(theta1, theta2), self.params) > threshold:
                return float(theta1), float(theta2)

    def _reset(self) -> None:
        self.drag = None
        if self.mode is Mode.SINGLE:
            self._set_single(physics.make_state(*self._random_angles()))
        elif self.mode is Mode.BUTTERFLY:
            self._spawn_butterfly(self.n)
        elif self.mode is Mode.CHAIN:
            self._start_chain()
        else:
            self._start_map()

    def _enter_map(self) -> None:
        self.drag = None
        self.mode_before_map = self.mode
        self.mode = Mode.MAP
        w, h = self.cfg.map_resolution
        stale = self.chaos_map is None or self.chaos_map.params != self.params
        if stale or (self.chaos_map.width, self.chaos_map.height) != (w, h):
            self._start_map()

    def _start_map(self) -> None:
        w, h = self.cfg.map_resolution
        self.chaos_map = ChaosMap(w, h, self.params, dt=self.cfg.map_dt, t_max=self.cfg.map_t_max)
        self.map_saved_to = None
        self.map_started = time.perf_counter()
        self.map_elapsed = 0.0

    # ------------------------------------------------------------------ dragging

    def _to_pixels(self, x: float, y: float) -> tuple[float, float]:
        w, h = self.screen.get_size()
        return x * w, y * h

    def _grab(self, x: float, y: float) -> None:
        sx, sy = self._to_pixels(x, y)
        if self.mode is Mode.CHAIN:
            return
        if self.mode is Mode.MAP:
            rect = render.map_rect(self.screen.get_size())
            if rect.collidepoint(sx, sy):
                u, v = (sx - rect.left) / rect.width, (sy - rect.top) / rect.height
                self._set_single(physics.make_state(*self.chaos_map.angles_at(u, v)))
            return

        x1, y1, x2, y2 = physics.positions(self.render_state(), self.params)
        candidates = []
        for bob, (bx, by) in ((1, (x1, y1)), (2, (x2, y2))):
            px, py = self.view.to_screen(bx, by)
            dist = np.hypot(px - sx, py - sy)
            i = int(np.argmin(dist))
            candidates.append((float(dist[i]), bob, i))
        dist, bob, i = min(candidates)
        if dist > self.cfg.grab_radius_px:
            return
        theta1 = float(self.state[0, i] - self.offsets[0, i])
        theta2 = float(self.state[2, i] - self.offsets[2, i])
        self.drag = Drag(bob, self.view.to_world(sx, sy), theta1, theta2)

    def _update_drag(self) -> None:
        d = self.drag
        tx, ty = d.target
        if d.bob == 1:
            d.theta1 = physics.angle_of(tx, ty, near=d.theta1)
        else:
            d.theta1, d.theta2 = physics.solve_tip_ik(tx, ty, self.params, d.theta1, d.theta2)
        d.history.append((self.wall_time, d.theta1, d.theta2))
        omega1, omega2 = self._drag_velocity()

        self.state = self.offsets.copy()
        self.state[0] += d.theta1
        self.state[1] = omega1
        self.state[2] += d.theta2
        self.state[3] = omega2
        self.prev_state = self.state.copy()
        self.accumulator = 0.0

    def _drag_velocity(self) -> tuple[float, float]:
        """Angular velocities (in simulated time) implied by the recent drag motion."""
        history = self.drag.history
        t_now, a_now, b_now = history[-1]
        old = next((h for h in history if h[0] >= t_now - self.FLING_WINDOW), history[0])
        span = t_now - old[0]
        if span < 1e-3:
            return 0.0, 0.0
        limit = self.cfg.max_fling_omega
        speed = SPEED_PRESETS[self.speed_index]
        omega1 = float(np.clip((a_now - old[1]) / span / speed, -limit, limit))
        omega2 = float(np.clip((b_now - old[2]) / span / speed, -limit, limit))
        return omega1, omega2

    def _release(self) -> None:
        if self.drag is None:
            return
        self.drag = None
        self.energy0 = physics.energy(self.state, self.params)
        self._new_run()  # a fling starts a new run (and dragging re-synchronized the swarm)

    # ------------------------------------------------------------------ update

    def update(self, frame_dt: float) -> None:
        self.wall_time += frame_dt
        if self.mode is Mode.MAP:
            self._update_map()
            return
        if self.mode is Mode.CHAIN:
            self._update_chain(frame_dt)
            return
        if self.paused and self.drag is None:
            return

        speed = SPEED_PRESETS[self.speed_index]
        self.anim_time += frame_dt * speed
        record_trail = self.mode is Mode.SINGLE and self.show_trail

        if self.drag is not None:
            self._update_drag()
            if record_trail:
                self._push_trail(self.state, self.anim_time)
            return
        if self.paused:
            return

        dt = self.cfg.dt
        self.accumulator += frame_dt * speed
        steps = int(self.accumulator / dt)
        if steps > self.cfg.max_substeps_per_frame:  # can't keep up: drop time rather than spiral
            steps = self.cfg.max_substeps_per_frame
            self.accumulator = steps * dt
        self.accumulator -= steps * dt
        for k in range(steps):
            self.prev_state = self.state
            self.state = physics.rk4_step(self.state, dt, self.params)
            if record_trail:
                self._push_trail(self.state, self.anim_time - (steps - 1 - k) * dt)
            if self.mode is Mode.SINGLE and self.ghost is not None:
                self.ghost_prev = self.ghost
                self.ghost = physics.rk4_step(self.ghost, dt, self.params)
        if self.mode is Mode.SINGLE:
            self._probe_section()
            if self.ghost is not None and self.ghost_split is None and self._ghost_gap() > self.GHOST_SPLIT:
                self.ghost_split = self.anim_time - self.ghost_t0
        if self.mode is Mode.BUTTERFLY:
            self._measure_spread()

    def _push_trail(self, state: np.ndarray, t: float) -> None:
        s = state[:, 0]
        _, _, x2, y2 = physics.positions(s, self.params)
        vx, vy = physics.tip_velocity(s, self.params)
        self.trail.push(float(x2), float(y2), math.hypot(vx, vy), t)

    def render_state(self) -> np.ndarray:
        """State interpolated between physics steps, for smooth motion at any speed."""
        alpha = self.accumulator / self.cfg.dt
        return self.prev_state + (self.state - self.prev_state) * alpha

    def _update_map(self) -> None:
        cmap = self.chaos_map
        if cmap.done:
            return
        deadline = time.perf_counter() + self.MAP_FRAME_BUDGET
        while not cmap.done and time.perf_counter() < deadline:
            cmap.advance(1)
        if cmap.done:
            self.map_elapsed = time.perf_counter() - self.map_started
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = Path(self.cfg.screenshot_dir) / f"chaos_map_{cmap.width}x{cmap.height}_{stamp}.png"
            self.map_saved_to = save_png(cmap.image, path)
            self._show_toast(f"saved {self.map_saved_to}")

    # ------------------------------------------------------------------ drawing

    def draw(self) -> None:
        screen = self.screen
        screen.blit(self.background, (0, 0))
        if self.mode is Mode.MAP:
            self.map_renderer.draw(screen, self.chaos_map, self.font, self._map_status())
        elif self.mode is Mode.CHAIN:
            self._draw_chain()
        else:
            state = self.render_state()
            grabbed = self.drag.bob if self.drag else None
            if self.mode is Mode.SINGLE:
                s = state[:, 0]
                vx, vy = physics.tip_velocity(s, self.params)
                speed = math.hypot(vx, vy)
                rgb = render.hsv_to_rgb(render.speed_hue(speed, self.params), 0.75, 1.0) * 255
                tip_color = tuple(int(c) for c in rgb)
                if self.show_trail:
                    _, _, x2, y2 = physics.positions(s, self.params)
                    self.trail.draw(screen, self.view, self.params, self.anim_time, head=(float(x2), float(y2), speed))
                if self.show_ghost and self.ghost is not None and self.drag is None:
                    alpha = self.accumulator / self.cfg.dt
                    render.draw_ghost(screen, self.view, self.ghost_prev + (self.ghost - self.ghost_prev) * alpha, self.params)
                render.draw_pendulum(screen, self.view, s, self.params, tip_color, grabbed)
            else:
                self.swarm.draw(screen, self.view, state, self.params, self.colors)
                if grabbed is not None:
                    x1, y1, x2, y2 = physics.positions(state[:, self.ref], self.params)
                    center = self.view.to_screen(*((x1, y1) if grabbed == 1 else (x2, y2)))
                    pygame.draw.aacircle(screen, (255, 255, 255), center, self.view.bob_radius + 4, 2)
        if self.show_plots and self.mode in (Mode.SINGLE, Mode.BUTTERFLY):
            self._draw_plots()
        if self.show_hud:
            self._draw_hud()
        if self.toast and self.toast[1] > self.wall_time:
            w, h = screen.get_size()
            render.blit_text(screen, self.font, self.toast[0], (w / 2, h - 44), HUD_COLOR, anchor="midbottom")

    def _draw_hud(self) -> None:
        fps = self.clock.get_fps()
        speed = SPEED_PRESETS[self.speed_index]
        g_name = GRAVITY_PRESETS[self.gravity_index][0] if self.gravity_index >= 0 else "custom"
        dt = self._chain_dt() if self.mode is Mode.CHAIN else self.cfg.dt
        count = {Mode.MAP: "", Mode.CHAIN: f"   {self.chain_links} links"}.get(self.mode, f"   N = {self.n}")
        lines = [
            (f"FPS {fps:5.1f}   {self.mode.name.lower()}{count}", HUD_COLOR),
            (f"speed ×{speed:g}   g = {self.params.g:g} m/s² ({g_name})   dt = 1/{round(1 / dt)} s", HUD_COLOR),
        ]
        if self.mode is Mode.CHAIN:
            drift = (self.chain.energy() - self.chain_energy0) / self.chain.energy_scale()
            lines.append((f"energy {self.chain.energy():+9.4f} J   drift {abs(drift) * 100:.5f} %", HUD_COLOR))
        elif self.mode is not Mode.MAP:
            energies = physics.energy(self.state, self.params)
            text = f"energy {energies[self.ref]:+9.4f} J"
            if self.drag is None:  # drift is meaningless while a hand is adding energy
                drift = (energies - self.energy0) / physics.energy_scale(self.params)
                label = "drift" if self.n == 1 else "max drift"
                text += f"   {label} {float(np.max(np.abs(drift))) * 100:.5f} %"
            lines.append((text, HUD_COLOR))
        if self.mode is Mode.SINGLE and self.show_ghost and self.ghost is not None and self.drag is None:
            lines.append((self._ghost_status(), (150, 165, 255)))
        flags = [name for name, on in (("PAUSED", self.paused), ("DRAGGING", self.drag is not None)) if on]
        if flags:
            lines.append(("  ".join(flags), (255, 200, 120)))
        render.draw_panel(self.screen, self.font, lines, (12, 12))

        w, h = self.screen.get_size()
        if self.mode is Mode.MAP:
            help_text = "click map: launch that pendulum   M back   R recompute   G gravity   S screenshot   H hud   Esc quit"
        elif self.mode is Mode.CHAIN:
            help_text = "[ ] links   N back   Space pause   R restart   T trail   +/- speed   G gravity   S screenshot   H hud   Esc quit"
        else:
            help_text = (
                "drag bobs   Space pause   R reset   T trail   +/- speed   G gravity   "
                "B butterfly   M map   N chain   O ghost   P plots   H hud   Esc quit"
            )
        render.blit_text(self.screen, self.font, help_text, (w / 2, h - 12), HUD_DIM_COLOR, anchor="midbottom")

    # ------------------------------------------------------------------ measurements

    SPREAD_SECONDS = 15.0  # longest the butterfly measurement runs (it usually saturates well before)
    PROBE_STEPS = 100  # physics steps per frame for the section's probe (≈ 50× real time)
    PROBE_DT = 1.0 / 120.0
    PROBE_DOTS = 600  # dots per run; then the probe rests

    def _new_run(self) -> None:
        """A fresh start: new colour for the section's dots, and the swarm's spread measured anew."""
        self.runs += 1
        self.run_color = tuple(int(c) for c in render.hsv_to_rgb((0.62 + 0.618034 * self.runs) % 1.0, 0.65, 1.0) * 255)
        self.spread_t0 = self.anim_time
        self.spread = ([], [])
        self.spread_fit = None
        self.spread_window = self.SPREAD_SECONDS
        self.probe = self.state[:, 0].copy() if hasattr(self, "state") else None
        self.probe_dots = 0
        if hasattr(self, "state"):
            self.ghost = self.state[:, 0] + np.array([self.GHOST_OFFSET, 0.0, 0.0, 0.0])
            self.ghost_prev = self.ghost.copy()
            self.ghost_t0 = self.anim_time
            self.ghost_split = None

    GHOST_OFFSET = 1e-6  # rad: how far the ghost's inner arm starts from the real one
    GHOST_SPLIT = 0.05  # m: tips this far apart count as visibly split

    def _ghost_gap(self) -> float:
        """Distance between the real tip and the ghost's, in metres."""
        _, _, x2, y2 = physics.positions(self.state[:, 0], self.params)
        _, _, gx, gy = physics.positions(self.ghost, self.params)
        return math.hypot(float(x2 - gx), float(y2 - gy))

    def _ghost_status(self) -> str:
        if self.ghost_split is None:
            return f"ghost: started 0.000001 rad away · still together after {self.anim_time - self.ghost_t0:.1f} s"
        return f"ghost: started 0.000001 rad away · split after {self.ghost_split:.1f} s · now {self._ghost_gap():.2f} m apart"

    def _probe_section(self) -> None:
        """Run the current pendulum's future fast, off screen, collecting its section dots.

        At real speed the inner arm passes the bottom only every second or two: far too few
        dots to see the curves. The probe is the same run (same start, same physics), just
        ahead of what's on screen.
        """
        if self.probe is None or self.probe_dots >= self.PROBE_DOTS:
            return
        for _ in range(self.PROBE_STEPS):
            before = self.probe
            self.probe = physics.rk4_step(before, self.PROBE_DT, self.params)
            crossing = analysis.section_crossing(before, self.probe)
            if crossing is not None:
                self.section.add(*crossing, self.run_color)
                self.probe_dots += 1

    def _measure_spread(self) -> None:
        times, values = self.spread
        t = self.anim_time - self.spread_t0
        if self.n > 1 and t <= self.spread_window:
            times.append(t)
            values.append(analysis.spread(self.state, self.ref, self.params))
            if values[-1] > -0.3 and self.spread_window == self.SPREAD_SECONDS:  # scattered: zoom the time axis to fit
                self.spread_window = float(np.clip(np.ceil(1.6 * t), 4.0, self.SPREAD_SECONDS))
            if len(times) % 15 == 0:
                self.spread_fit = analysis.lyapunov(times, values)

    def _draw_plots(self) -> None:
        w, _ = self.screen.get_size()
        if self.mode is Mode.BUTTERFLY:
            rect = pygame.Rect(w - 392, 12, 380, 240)
            render.draw_divergence(self.screen, self.font, rect, *self.spread, self.spread_fit, self.spread_window)
        elif self.mode is Mode.SINGLE:
            rect = pygame.Rect(w - 392, 12, 380, 340)
            omega_max = 4.0 * math.sqrt(self.params.g / self.params.L2)
            self.section.draw(self.screen, self.font, rect, omega_max)

    # ------------------------------------------------------------------ chain

    MAX_LINKS = 12

    def _chain_dt(self) -> float:
        """Longer chains move faster at the tip: a smaller step keeps energy conserved."""
        return 1.0 / (120.0 * self.chain_links)

    def _start_chain(self) -> None:
        """A fresh chain, flung out sideways so it has plenty of energy to tangle itself up."""
        self.chain = Chain(self.chain_links, self.params.L1 + self.params.L2, self.params.g)
        angles = self.rng.uniform(1.6, 2.6) + np.cumsum(self.rng.normal(0.0, 0.25, self.chain_links))
        self.chain.state[0] = angles
        self.chain_prev = self.chain.state.copy()
        self.chain_accumulator = 0.0
        self.chain_energy0 = self.chain.energy()
        self.chain_trail.clear()

    def _update_chain(self, frame_dt: float) -> None:
        chain = self.chain
        if chain.g != self.params.g:  # gravity preset changed
            chain.g = self.params.g
            self.chain_energy0 = chain.energy()
        if self.paused:
            return
        speed = SPEED_PRESETS[self.speed_index]
        self.anim_time += frame_dt * speed
        dt = self._chain_dt()
        self.chain_accumulator += frame_dt * speed
        steps = min(int(self.chain_accumulator / dt), 8 * self.cfg.max_substeps_per_frame)
        self.chain_accumulator = min(self.chain_accumulator - steps * dt, dt)
        every = max(1, round(self.cfg.dt / dt))  # trail points at the usual rate
        for k in range(steps):
            self.chain_prev = chain.state
            chain.step(dt)
            if self.show_trail and (k + 1) % every == 0:
                x, y = chain.joints()
                vx = np.sum(chain.l * chain.state[1] * np.cos(chain.state[0]))
                vy = np.sum(chain.l * chain.state[1] * np.sin(chain.state[0]))
                self.chain_trail.push(float(x[-1]), float(y[-1]), math.hypot(vx, vy), self.anim_time - (steps - 1 - k) * dt)

    def _draw_chain(self) -> None:
        chain = self.chain
        state = self.chain_prev + (chain.state - self.chain_prev) * (self.chain_accumulator / self._chain_dt())
        x, y = chain.joints(state)
        theta, omega = state
        speed = math.hypot(np.sum(chain.l * omega * np.cos(theta)), np.sum(chain.l * omega * np.sin(theta)))
        if self.show_trail:
            self.chain_trail.draw(self.screen, self.view, self.params, self.anim_time, head=(float(x[-1]), float(y[-1]), speed))
        points = [self.view.pivot] + [self.view.to_screen(px, py) for px, py in zip(x, y)]
        rod = max(2, round(self.view.bob_radius / (2 + chain.links / 4)))
        pygame.draw.aalines(self.screen, config.ROD_COLOR, False, points)
        for a, b in zip(points, points[1:]):
            pygame.draw.line(self.screen, config.ROD_COLOR, a, b, rod)
        pygame.draw.aacircle(self.screen, config.PIVOT_COLOR, points[0], max(3.0, self.view.bob_radius * 0.45))
        radius = max(3.0, self.view.bob_radius * min(1.0, 3.0 / chain.links) ** 0.5)
        for point in points[1:-1]:
            pygame.draw.aacircle(self.screen, config.BOB1_COLOR, point, radius * 0.8)
        tip = tuple(int(c) for c in render.hsv_to_rgb(render.speed_hue(speed, self.params), 0.75, 1.0) * 255)
        pygame.draw.aacircle(self.screen, tip, points[-1], radius)
        pygame.draw.aacircle(self.screen, (255, 255, 255), points[-1], radius * 0.45)

    def _map_status(self) -> list[str]:
        cmap = self.chaos_map
        w, h = cmap.width, cmap.height
        if cmap.done:
            head = f"chaos map {w}×{h} done in {self.map_elapsed:.1f} s"
            if self.map_saved_to:
                head += f" · saved {self.map_saved_to}"
        else:
            head = f"chaos map {w}×{h} · t = {cmap.time:4.1f} / {cmap.t_max:g} s · {cmap.active:,} pixels still swinging"
        lines = [head]

        if self.pointer is not None:
            rect = render.map_rect(self.screen.get_size())
            sx, sy = self._to_pixels(*self.pointer)
            if rect.collidepoint(sx, sy):
                u, v = (sx - rect.left) / rect.width, (sy - rect.top) / rect.height
                theta1, theta2 = cmap.angles_at(u, v)
                col = min(int(u * w), w - 1)
                row = min(int(v * h), h - 1)
                t = cmap.flip_time[row * w + col]
                if np.isfinite(t):
                    outcome = f"flips after {t:.2f} s"
                elif physics.energy(physics.make_state(theta1, theta2), self.params) < physics.flip_energy_threshold(self.params):
                    outcome = "can never flip (not enough energy)"
                else:
                    outcome = "no flip yet" if not cmap.done else f"no flip within {cmap.t_max:g} s"
                lines.append(f"θ₁ = {theta1:+.3f}  θ₂ = {theta2:+.3f}  →  {outcome}")
        return lines

    # ------------------------------------------------------------------ misc

    def _layout(self) -> None:
        self.screen = pygame.display.get_surface()
        size = self.screen.get_size()
        self.view.resize(size, self.params)
        self.background = render.make_background(size)

    def _show_toast(self, text: str, seconds: float = 3.0) -> None:
        self.toast = (text, self.wall_time + seconds)

    def _save_screenshot(self) -> None:
        directory = Path(self.cfg.screenshot_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"chaos_pendulum_{time.strftime('%Y%m%d_%H%M%S')}_{int(self.wall_time * 1000) % 1000:03d}.png"
        pygame.image.save(self.screen, str(path))
        self._show_toast(f"saved {path}")
