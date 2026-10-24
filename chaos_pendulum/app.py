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
import textwrap
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pygame

from chaos_pendulum import drawing, music, physics, render
from chaos_pendulum.band import VOICES, Band
from chaos_pendulum.chaos_map import ChaosMap, save_png
from chaos_pendulum.config import GRAVITY_PRESETS, HUD_COLOR, HUD_DIM_COLOR, MUSIC_COLOR, SPEED_PRESETS, WARN_COLOR, Config
from chaos_pendulum.events import Action, Event, EventQueue, Grab, InputSource, Move, Release, SpawnButterfly
from chaos_pendulum.music import MusicFrame, MusicInput, SystemAudio
from chaos_pendulum.nowplaying import NowPlaying, Track


class Mode(Enum):
    SINGLE = auto()
    BUTTERFLY = auto()
    MAP = auto()
    DRAW = auto()
    BAND = auto()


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
        (pygame.K_a, pygame.KSCAN_A, Action.TOGGLE_MUSIC),
        (pygame.K_d, pygame.KSCAN_D, Action.TOGGLE_DRAW),
        (pygame.K_p, pygame.KSCAN_P, Action.TOGGLE_BAND),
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
    PEN_SPEED = 360.0  # pixels per second the drawing machine's pen moves at speed ×1
    PORTRAIT_MIN_SECONDS = 20.0  # shorter song portraits (quick toggles) aren't saved
    DRAW_SIZE = 1.8  # title width, in pendulum reaches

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

        # Music mode: off until toggled. Tests swap the factories for fakes.
        self.music_factory: Callable[[], MusicInput] = lambda: SystemAudio(self.cfg.music_source)
        self.nowplaying_factory: Callable[[], NowPlaying] = NowPlaying
        self.music: MusicInput | None = None
        self.music_frame = MusicFrame()
        self.fx = render.MusicFX()

        # Drawing machine: a chain of spinning arms writes the title of the song playing.
        self.nowplaying: NowPlaying | None = None  # started the first time draw mode opens
        self.machine: drawing.Machine | None = None
        self.machine_renderer = render.DrawingRenderer()
        self.drawn_track: Track | None = None  # whose title is drawn; None = placeholder
        # A title takes a moment to turn into arms: done off the main loop so the animation
        # doesn't stall when the song changes.
        self.builder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drawings")
        self.building: tuple[Track, Future] | None = None
        self.draw_span: tuple[int, int] | None = None  # ink the pen laid down this frame
        self.pen: complex | None = None  # pen position on screen
        self.mode_before_draw = Mode.SINGLE

        # Pendulum band: three pendulums, one each for the bass, the mids and the treble.
        self.band = Band(self.rng, self.cfg.dt)
        self.band_views = [render.View(self.screen.get_size(), voice.params) for voice in VOICES]
        self.band_trails = [render.Trail(self.cfg.trail_seconds, self.cfg.dt) for _ in VOICES]
        self.band_flash = np.zeros(len(VOICES))  # 1 on a hit, then fades
        self.mode_before_band = Mode.SINGLE

        # Song portrait: a long exposure of the tips' paths through one song, saved when it ends.
        self.portrait = render.Portrait(self.screen.get_size())
        self.portrait_key = None  # (song, mode, window size) it belongs to; None = not exposing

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
        if self.music is not None:
            self._toggle_music()
        if self.nowplaying is not None:
            self.nowplaying.stop()
        self.builder.shutdown(wait=False, cancel_futures=True)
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
                if self.mode is Mode.MAP:
                    self._start_map()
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
            case Action.TOGGLE_MUSIC:
                self._toggle_music()
            case Action.TOGGLE_DRAW:
                if self.mode is Mode.DRAW:
                    self.mode = self.mode_before_draw
                else:
                    self._enter_draw()
            case Action.TOGGLE_BAND:
                if self.mode is Mode.BAND:
                    self.mode = self.mode_before_band
                else:
                    self._enter_band()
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
        self.portrait.lift()
        if self.mode is Mode.SINGLE:
            self._set_single(physics.make_state(*self._random_angles()))
        elif self.mode is Mode.BUTTERFLY:
            self._spawn_butterfly(self.n)
        elif self.mode is Mode.DRAW:
            self.machine.show(self.machine.drawing)  # draw it again
        elif self.mode is Mode.BAND:
            self.band.reset()
            for trail in self.band_trails:
                trail.clear()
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
        if self.mode in (Mode.DRAW, Mode.BAND):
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

    # ------------------------------------------------------------------ update

    def update(self, frame_dt: float) -> None:
        self.wall_time += frame_dt
        if self.music is not None:
            self.music_frame = self.music.take()
            self._check_portrait()
        if self.mode is Mode.MAP:
            self._update_map()
            return
        if self.mode is Mode.DRAW:
            self._update_draw(frame_dt)
            return
        if self.mode is Mode.BAND:
            self._update_band(frame_dt)
            return
        self._advance(frame_dt)
        if self.music is not None:
            self._update_fx(frame_dt)

    def _advance(self, frame_dt: float) -> None:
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
        if self.music is not None:
            self.state = music.drive(self.state, self.params, self.music_frame, frame_dt * speed, self.rng)

        dt = self.cfg.dt
        self.accumulator += frame_dt * speed
        steps = int(self.accumulator / dt)
        if steps > self.cfg.max_substeps_per_frame:  # can't keep up: drop time rather than spiral
            steps = self.cfg.max_substeps_per_frame
            self.accumulator = steps * dt
        self.accumulator -= steps * dt
        exposing = self.portrait_key is not None and self.mode is Mode.SINGLE
        visited = []
        for k in range(steps):
            self.prev_state = self.state
            self.state = physics.rk4_step(self.state, dt, self.params)
            if record_trail:
                self._push_trail(self.state, self.anim_time - (steps - 1 - k) * dt)
            if exposing:
                visited.append(self.state[:, 0])
        if visited:
            states = np.stack(visited, axis=1)
            _, _, x2, y2 = physics.positions(states, self.params)
            vx, vy = physics.tip_velocity(states, self.params)
            hue = render.speed_hue(np.hypot(vx, vy), self.params) + self.fx.hue
            self.portrait.add(0, np.stack(self.view.to_screen(x2, y2), axis=1), render.hsv_to_rgb(hue, 0.8, 1.0))
            self.portrait.seconds += frame_dt

    def _push_trail(self, state: np.ndarray, t: float) -> None:
        s = state[:, 0]
        _, _, x2, y2 = physics.positions(s, self.params)
        vx, vy = physics.tip_velocity(s, self.params)
        self.trail.push(float(x2), float(y2), math.hypot(vx, vy), t, self.fx.hue)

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
        elif self.mode is Mode.DRAW:
            self._draw_machine()
        elif self.mode is Mode.BAND:
            self._draw_band()
        else:
            state = self.render_state()
            grabbed = self.drag.bob if self.drag else None
            fx = self.fx
            gain = 1.0
            if self.music is not None:
                fx.draw(screen, self.view)
                gain = 0.8 + 0.4 * fx.bass + 0.3 * fx.flash
            if self.mode is Mode.SINGLE:
                s = state[:, 0]
                vx, vy = physics.tip_velocity(s, self.params)
                speed = math.hypot(vx, vy)
                rgb = render.hsv_to_rgb(render.speed_hue(speed, self.params) + fx.hue, 0.75, 1.0) * 255
                tip_color = tuple(int(c) for c in rgb)
                if self.show_trail:
                    _, _, x2, y2 = physics.positions(s, self.params)
                    head = (float(x2), float(y2), speed, fx.hue)
                    self.trail.draw(screen, self.view, self.params, self.anim_time, head=head, gain=gain)
                tip_scale = 1.0 + 0.3 * fx.bass + 0.35 * fx.flash
                render.draw_pendulum(screen, self.view, s, self.params, tip_color, grabbed, tip_scale)
            else:
                self.swarm.draw(screen, self.view, state, self.params, self.colors, gain)
                if grabbed is not None:
                    x1, y1, x2, y2 = physics.positions(state[:, self.ref], self.params)
                    center = self.view.to_screen(*((x1, y1) if grabbed == 1 else (x2, y2)))
                    pygame.draw.aacircle(screen, (255, 255, 255), center, self.view.bob_radius + 4, 2)
        if self.show_hud:
            self._draw_hud()
        if self.toast and self.toast[1] > self.wall_time:
            w, h = screen.get_size()
            render.blit_text(screen, self.font, self.toast[0], (w / 2, h - 44), HUD_COLOR, anchor="midbottom")

    def _draw_hud(self) -> None:
        fps = self.clock.get_fps()
        speed = SPEED_PRESETS[self.speed_index]
        g_name = GRAVITY_PRESETS[self.gravity_index][0] if self.gravity_index >= 0 else "custom"
        swinging = self.mode in (Mode.SINGLE, Mode.BUTTERFLY)
        if self.mode is Mode.DRAW:
            count = f"   {drawing.ARMS} arms"
        elif self.mode is Mode.BAND:
            count = "   " + " · ".join(voice.name for voice in VOICES)
        else:
            count = f"   N = {self.n}" if swinging else ""
        lines = [
            (f"FPS {fps:5.1f}   {self.mode.name.lower()}{count}", HUD_COLOR),
            (f"speed ×{speed:g}   g = {self.params.g:g} m/s² ({g_name})   dt = 1/{round(1 / self.cfg.dt)} s", HUD_COLOR),
        ]
        if self.mode in (Mode.DRAW, Mode.BAND):  # the gravity presets don't apply here
            lines[1] = (f"speed ×{speed:g}", HUD_COLOR)
        if swinging:
            energies = physics.energy(self.state, self.params)
            text = f"energy {energies[self.ref]:+9.4f} J"
            if self.music is not None:
                text += "   driven by the music"
            elif self.drag is None:  # drift is meaningless while a hand is adding energy
                drift = (energies - self.energy0) / physics.energy_scale(self.params)
                label = "drift" if self.n == 1 else "max drift"
                text += f"   {label} {float(np.max(np.abs(drift))) * 100:.5f} %"
            lines.append((text, HUD_COLOR))
        if self.music is not None:
            lines.append(self._music_status())
        if self.mode is Mode.DRAW:
            lines.append(self._drawing_status())
        flags = [name for name, on in (("PAUSED", self.paused), ("DRAGGING", self.drag is not None)) if on]
        if flags:
            lines.append(("  ".join(flags), WARN_COLOR))
        render.draw_panel(self.screen, self.font, lines, (12, 12))

        w, h = self.screen.get_size()
        if self.mode is Mode.MAP:
            help_text = "click map: launch that pendulum   M back   R recompute   G gravity   S screenshot   H hud   Esc quit"
        elif self.mode is Mode.DRAW:
            help_text = (
                "drawing machine   D back   A music   R redraw   Space pause   +/- speed   "
                "S screenshot   H hud   Esc quit"
            )
        elif self.mode is Mode.BAND:
            help_text = (
                "pendulum band   P back   A music   R reset   T trails   Space pause   +/- speed   "
                "S screenshot   H hud   Esc quit"
            )
        elif self.music is not None:
            help_text = (
                "music mode   A off   P band   D draw   B butterfly   R reset   +/- speed   drag bobs   "
                "S screenshot   H hud   Esc quit"
            )
        else:
            help_text = (
                "drag bobs   Space pause   R reset   T trail   +/- speed   G gravity   B butterfly   "
                "M map   A music   P band   D draw   H hud   Esc quit"
            )
        render.blit_text(self.screen, self.font, help_text, (w / 2, h - 12), HUD_DIM_COLOR, anchor="midbottom")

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

    # ------------------------------------------------------------------ music

    def _toggle_music(self) -> None:
        if self.music is None:
            self.music = self.music_factory()
            self.music.start()
            self._watch_songs()
            self._show_toast("music mode on: play something!")
        else:
            self._finish_portrait()
            self.portrait_key = None
            self.music.stop()
            self.music = None
            self.music_frame = MusicFrame()
            self.fx.reset()
            self.energy0 = physics.energy(self.state, self.params)
            self._show_toast("music mode off")

    def _update_fx(self, frame_dt: float) -> None:
        s = self.render_state()[:, self.ref]
        _, _, x2, y2 = physics.positions(s, self.params)
        vx, vy = physics.tip_velocity(s, self.params)
        moving = 0.0 if self.paused and self.drag is None else SPEED_PRESETS[self.speed_index]
        px_per_s = self.view.scale * moving
        tip = self.view.to_screen(float(x2), float(y2))
        self.fx.update(self.music_frame, frame_dt, tip, (float(vx) * px_per_s, -float(vy) * px_per_s))

    def _music_status(self) -> tuple[str, tuple]:
        if getattr(self.music, "error", False):
            return f"♪ {self.music.status}", WARN_COLOR
        f = self.music_frame
        meter = "█" * round(8 * f.level) + "·" * (8 - round(8 * f.level))
        bass = "█" * round(4 * f.bass) + "·" * (4 - round(4 * f.bass))
        tempo = f"{f.bpm:3.0f} bpm" if f.bpm else "  … bpm"
        portrait = ""
        if self.portrait_key is not None:
            minutes, seconds = divmod(int(self.portrait.seconds), 60)
            portrait = f"   portrait {minutes}:{seconds:02d}"
        return f"♪ {self.music.status}   level {meter}  bass {bass}  {tempo}{portrait}", MUSIC_COLOR

    def _watch_songs(self) -> None:
        """Start asking music players what's playing, if nothing is asking yet."""
        if self.nowplaying is None:
            self.nowplaying = self.nowplaying_factory()
            self.nowplaying.start()

    # ------------------------------------------------------------------ song portrait

    def _check_portrait(self) -> None:
        """A new song, mode or window size ends the current portrait and starts the next."""
        exposing = self.mode in (Mode.SINGLE, Mode.BAND)
        key = (self.nowplaying.track, self.mode, self.screen.get_size()) if exposing else None
        if key != self.portrait_key:
            self._finish_portrait()
            self.portrait.clear(self.screen.get_size())
            self.portrait_key = key

    def _finish_portrait(self) -> None:
        """Save the portrait of the song that just ended, if it played long enough."""
        if self.portrait_key is None or self.portrait.seconds < self.PORTRAIT_MIN_SECONDS:
            return
        track, mode = self.portrait_key[0], self.portrait_key[1]
        title = track.title if track else "Untitled song"
        minutes, seconds = divmod(int(self.portrait.seconds), 60)
        subtitle = " · ".join(
            part for part in (track.artist if track else "", f"{minutes}:{seconds:02d}", mode.name.lower(), time.strftime("%Y-%m-%d")) if part
        )
        slug = "".join(c if c.isalnum() else "_" for c in title.lower()).strip("_")[:40] or "song"
        path = Path(self.cfg.screenshot_dir) / f"portrait_{slug}_{time.strftime('%Y%m%d_%H%M%S')}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.portrait.image(title, subtitle), str(path))
        self.portrait.seconds = 0.0
        self._show_toast(f"saved song portrait {path}")

    # ------------------------------------------------------------------ pendulum band

    def _enter_band(self) -> None:
        self.drag = None
        self.mode_before_band = self.mode
        self.mode = Mode.BAND
        self._place_band()
        if self.music is None:  # the band only plays along to music
            self._toggle_music()

    def _place_band(self) -> None:
        """Three pendulums side by side, all at one scale so their sizes really differ."""
        w, h = self.screen.get_size()
        longest = max(v.params.L1 + v.params.L2 for v in VOICES)
        scale = min(0.45 * w / len(VOICES), 0.4 * h) / longest
        bob = max(4.0, 0.07 * scale)  # the mid pendulum's bob size; masses scale it from there
        for i, (view, voice) in enumerate(zip(self.band_views, VOICES)):
            pivot = (w * (2 * i + 1) / (2 * len(VOICES)), 0.42 * h)
            view.place((w, h), pivot, scale, voice.params.L1 + voice.params.L2, bob)

    def _update_band(self, frame_dt: float) -> None:
        frame = self.music_frame
        hits = np.array(frame.hits)
        self.band_flash = np.maximum(self.band_flash * math.exp(-frame_dt / 0.2), hits)
        self.fx.update(frame, frame_dt)
        if self.paused:
            return
        speed = SPEED_PRESETS[self.speed_index]
        self.anim_time += frame_dt * speed
        visited = self.band.advance(frame, frame_dt * speed, self.cfg.max_substeps_per_frame)
        p = self.band.params
        tips = []
        for k, state in enumerate(visited):
            t = self.anim_time - (len(visited) - 1 - k) * self.cfg.dt
            _, _, x2, y2 = physics.positions(state, p)
            vx, vy = physics.tip_velocity(state, p)
            tips.append((x2, y2))
            for i, trail in enumerate(self.band_trails):
                trail.push(float(x2[i]), float(y2[i]), math.hypot(vx[i], vy[i]), t)
        if tips and self.portrait_key is not None:
            x2, y2 = np.array(tips).transpose(1, 2, 0)  # (pendulum, step)
            for i, (view, voice) in enumerate(zip(self.band_views, VOICES)):
                color = np.tile(render.hsv_to_rgb(voice.hue, 0.8, 1.0), (len(tips), 1))
                self.portrait.add(i, np.stack(view.to_screen(x2[i], y2[i]), axis=1), color)
            self.portrait.seconds += frame_dt

        # Each pendulum's own hits throw sparks off its tip, in its colour.
        state = self.band.render_state()
        _, _, x2, y2 = physics.positions(state, p)
        vx, vy = physics.tip_velocity(state, p)
        for i, (view, voice) in enumerate(zip(self.band_views, VOICES)):
            if hits[i] > 0:
                tip = view.to_screen(float(x2[i]), float(y2[i]))
                velocity = (float(vx[i]) * view.scale * speed, -float(vy[i]) * view.scale * speed)
                self.fx.hit(tip, velocity, hits[i], voice.hue)

    def _draw_band(self) -> None:
        screen = self.screen
        self.fx.draw(screen, None)
        state = self.band.render_state()
        _, _, x2, y2 = physics.positions(state, self.band.params)
        vx, vy = physics.tip_velocity(state, self.band.params)
        frame = self.music_frame
        loudness = np.clip(np.array([frame.bass, frame.mid, frame.treble]), 0.0, 1.0)
        w, h = screen.get_size()
        for i, (view, voice, trail) in enumerate(zip(self.band_views, VOICES, self.band_trails)):
            flash = float(self.band_flash[i])
            if self.show_trail:
                head = (float(x2[i]), float(y2[i]), math.hypot(vx[i], vy[i]), 0.0)
                trail.draw(screen, view, voice.params, self.anim_time, head=head, gain=0.8 + 0.6 * flash, hue=voice.hue)
            color = tuple(int(c) for c in render.hsv_to_rgb(voice.hue, 0.7 - 0.5 * flash, 1.0) * 255)
            render.draw_pendulum(screen, view, state[:, i], voice.params, color, None, 1.0 + 0.6 * flash)

            # Name and a loudness meter for each part, along the bottom.
            x = view.pivot[0]
            render.blit_text(screen, self.font, voice.name.upper(), (x, h - 78), color, anchor="midbottom")
            bar = pygame.Rect(0, 0, 120, 6)
            bar.midtop = (round(x), h - 72)
            pygame.draw.rect(screen, (35, 36, 50), bar)
            pygame.draw.rect(screen, color, (bar.x, bar.y, round(bar.width * loudness[i]), bar.height))

    # ------------------------------------------------------------------ drawing machine

    def _enter_draw(self) -> None:
        self.drag = None
        self.mode_before_draw = self.mode
        self.mode = Mode.DRAW
        self._watch_songs()
        if self.machine is None:
            self.drawn_track = self.nowplaying.track
            self.machine = drawing.Machine(self._title_drawing(self.drawn_track))

    def _title_drawing(self, track: Track | None) -> drawing.FourierDrawing:
        """The song title, with the artist smaller underneath, as something the arms can draw."""
        lines = [("play a song", 1.0)]
        if track is not None:  # at most two lines each, so long names don't shrink everything
            title = textwrap.wrap(track.title, 14, max_lines=2, placeholder="…") or [track.title]
            artist = textwrap.wrap(track.artist, 20, max_lines=2, placeholder="…")
            lines = [(line, 1.0) for line in title] + [(line, 0.55) for line in artist]
        try:
            return drawing.FourierDrawing.from_lines(render.text_lines(lines), self.DRAW_SIZE)
        except ValueError:  # nothing drawable (e.g. glyphs the font lacks)
            return drawing.FourierDrawing.from_lines(render.text_lines([("♪", 1.0)]), self.DRAW_SIZE)

    def _update_draw(self, frame_dt: float) -> None:
        machine = self.machine
        track = self.nowplaying.track
        pending = self.building[0] if self.building else self.drawn_track
        if track is not None and track != pending:  # a new song: build its title in the background
            self.building = (track, self.builder.submit(self._title_drawing, track))
        if self.building is not None and self.building[1].done():
            track, title = self.building[0], self.building[1].result()
            self.building = None
            machine.show(title)
            self.drawn_track = track
            self._show_toast(f"drawing: {track}")

        cycles = 0.0
        if not self.paused:
            rate = self.PEN_SPEED / (machine.drawing.length * self.view.reach) * SPEED_PRESETS[self.speed_index]
            if self.music is not None:  # louder is faster, and the pen dashes on each beat
                rate *= 0.6 + 0.9 * self.music_frame.level + 1.5 * self.fx.flash
            cycles = frame_dt * rate
        self.draw_span = machine.advance(cycles, 0.0 if self.paused else frame_dt)

        tip = complex(*self.view.pivot) + drawing.arms(machine.coefficients, machine.t)[-1] * self.view.reach
        velocity = (tip - self.pen) / frame_dt if self.pen is not None and frame_dt > 0 else 0j
        self.pen = tip
        if self.music is not None:
            self.fx.update(self.music_frame, frame_dt, (tip.real, tip.imag), (velocity.real, velocity.imag))

    def _draw_machine(self) -> None:
        fx = self.fx
        if self.music is not None:
            fx.draw(self.screen, self.view)
            hue, pulse = fx.hue, min(1.0, fx.bass + fx.flash)
        else:  # without music, the ink runs through the colours as the drawing goes on
            hue, pulse = 0.55 + 0.5 * self.machine.progress, 0.0
        color = tuple(int(c) for c in render.hsv_to_rgb(hue, 0.7, 1.0) * 255)
        self.machine_renderer.draw(self.screen, self.view, self.machine, self.draw_span, color, pulse)

    def _drawing_status(self) -> tuple[str, tuple]:
        track = self.drawn_track
        if track is None:
            return f"✎ {self.nowplaying.status or 'waiting for a song'}", HUD_DIM_COLOR
        name = str(track) if len(str(track)) <= 60 else str(track)[:59] + "…"
        return f"✎ {name} · {self.machine.progress:.0%}", MUSIC_COLOR

    # ------------------------------------------------------------------ misc

    def _layout(self) -> None:
        self.screen = pygame.display.get_surface()
        size = self.screen.get_size()
        self.view.resize(size, self.params)
        self._place_band()
        self.background = render.make_background(size)

    def _show_toast(self, text: str, seconds: float = 3.0) -> None:
        self.toast = (text, self.wall_time + seconds)

    def _save_screenshot(self) -> None:
        directory = Path(self.cfg.screenshot_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"chaos_pendulum_{time.strftime('%Y%m%d_%H%M%S')}_{int(self.wall_time * 1000) % 1000:03d}.png"
        pygame.image.save(self.screen, str(path))
        self._show_toast(f"saved {path}")
