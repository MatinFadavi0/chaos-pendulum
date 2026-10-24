"""Headless smoke tests driving the app purely through its event interface."""

import os
import threading

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pytest

from chaos_pendulum import music, physics
from chaos_pendulum.app import App, Mode
from chaos_pendulum.config import Config
from chaos_pendulum.events import Action, Grab, Move, Release, SpawnButterfly
from chaos_pendulum.music import MusicFrame
from chaos_pendulum.nowplaying import Track


@pytest.fixture
def app(tmp_path):
    app = App(Config(seed=0, screenshot_dir=str(tmp_path), map_resolution=(24, 24), map_t_max=2.0))
    yield app
    import pygame

    pygame.quit()


def run(app, seconds):
    for _ in range(round(seconds * 60)):
        app.frame(1 / 60)


def tip_normalized(app, index=None):
    i = app.ref if index is None else index
    _, _, x2, y2 = physics.positions(app.render_state()[:, i], app.params)
    sx, sy = app.view.to_screen(x2, y2)
    w, h = app.screen.get_size()
    return sx / w, sy / h


def test_single_pendulum_swings_and_leaves_a_trail(app):
    start = app.state.copy()
    run(app, 0.5)
    assert not np.allclose(app.state, start)
    assert len(app.trail.points) > 100


def test_grab_move_release_flings_the_pendulum(app):
    run(app, 0.2)
    app.post(Grab(*tip_normalized(app)))
    run(app, 1 / 60)
    assert app.drag is not None and app.drag.bob == 2

    target = app.view.to_screen(1.5, 0.5)
    w, h = app.screen.get_size()
    for k in range(1, 11):  # sweep the tip rightwards over ten frames
        x, y = app.view.to_screen(-1.5 + 0.3 * k, 0.5)
        app.post(Move(x / w, y / h))
        run(app, 1 / 60)
    _, _, x2, y2 = physics.positions(app.state[:, 0], app.params)
    assert (x2, y2) == pytest.approx(app.view.to_world(*target), abs=1e-6)

    app.post(Release())
    run(app, 1 / 60)
    assert app.drag is None
    assert np.abs(app.state[[1, 3], 0]).max() > 1.0  # flung, not dropped from rest


def test_grab_far_from_any_bob_does_nothing(app):
    app.post(Grab(0.01, 0.99))
    run(app, 1 / 60)
    assert app.drag is None


def test_butterfly_mode_from_external_thread(app):
    thread = threading.Thread(target=app.post, args=(SpawnButterfly(200),))
    thread.start()
    thread.join()
    run(app, 1 / 60)
    assert app.mode is Mode.BUTTERFLY and app.n == 200
    spread = np.ptp(app.state[0])
    assert 0 < spread < 1e-3
    run(app, 0.5)

    app.post(Action.TOGGLE_BUTTERFLY)
    run(app, 1 / 60)
    assert app.mode is Mode.SINGLE and app.n == 1


def test_dragging_in_butterfly_mode_moves_the_whole_swarm(app):
    app.post(SpawnButterfly(50))
    run(app, 0.3)
    app.post(Grab(*tip_normalized(app)))
    app.post(Move(0.6, 0.7))
    run(app, 2 / 60)
    assert app.drag is not None
    # All pendulums share the dragged configuration, apart from their tiny offsets.
    assert np.ptp(app.state[0] - app.offsets[0]) < 1e-12
    assert np.ptp(app.state[2]) < 1e-12


def test_keyboard_actions(app):
    for action in (Action.PAUSE, Action.FASTER, Action.NEXT_GRAVITY, Action.TOGGLE_TRAIL, Action.TOGGLE_HUD):
        app.post(action)
    run(app, 1 / 60)
    state = app.state.copy()
    run(app, 0.2)
    assert np.array_equal(app.state, state)  # paused
    assert app.params.g != 9.81 and not app.show_trail and not app.show_hud

    app.post(Action.RESET)
    app.post(Action.SCREENSHOT)
    app.post(Action.QUIT)
    run(app, 1 / 60)
    assert not np.array_equal(app.state, state)
    assert len(os.listdir(app.cfg.screenshot_dir)) == 1
    assert not app.running


def test_chaos_map_mode_completes_saves_and_launches_on_click(app):
    app.post(Action.TOGGLE_MAP)
    run(app, 1 / 60)
    assert app.mode is Mode.MAP
    for _ in range(600):
        if app.chaos_map.done:
            break
        run(app, 1 / 60)
    assert app.chaos_map.done
    assert app.map_saved_to is not None and app.map_saved_to.exists()

    from chaos_pendulum.render import map_rect

    rect = map_rect(app.screen.get_size())
    w, h = app.screen.get_size()
    app.post(Grab((rect.left + 0.75 * rect.width) / w, (rect.top + 0.25 * rect.height) / h))
    run(app, 1 / 60)
    assert app.mode is Mode.SINGLE
    assert app.state[0, 0] == pytest.approx(np.pi / 2, abs=0.05)
    assert app.state[2, 0] == pytest.approx(np.pi / 2, abs=0.05)


class FakeMusic:
    """A loud song with a beat every half second, instead of recording the speakers."""

    status = "listening via fake"

    def __init__(self):
        self.started = self.stopped = False
        self.frames = 0

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def take(self):
        self.frames += 1
        beat = 1.0 if self.frames % 30 == 0 else 0.0
        hihat = 0.6 if self.frames % 15 == 5 else 0.0  # twice as often, off the beat
        return MusicFrame(level=1.0, bass=0.8, mid=0.5, treble=0.3, beat=beat, bpm=120.0, hits=(beat, 0.0, hihat))


class FakeNowPlaying:
    status = ""

    def __init__(self):
        self.track = Track("Test Song", "The Pendulums", "org.mpris.MediaPlayer2.test")

    def start(self):
        pass

    def stop(self):
        pass


def test_music_mode_drives_the_pendulum_and_draws_effects(app):
    fake = FakeMusic()
    app.music_factory = lambda: fake
    app._set_single(physics.make_state(0.2, 0.2))  # start nearly at rest
    app.post(Action.TOGGLE_MUSIC)
    run(app, 1 / 60)
    assert fake.started and app.music is fake

    for _ in range(14):  # 7 s with a beat every 0.5 s; screenshot partway to see it on screen
        run(app, 0.5)
        assert len(app.fx.sparks)
    app.post(Action.SCREENSHOT)
    run(app, 1 / 60)
    assert music.normalized_energy(app.state[:, 0], app.params) > 1.0  # pumped up to wild flips
    assert any(point[4] != 0.0 for point in app.trail.points)  # trail tinted by the beat hues

    app.post(SpawnButterfly(100))
    run(app, 1.0)
    assert app.mode is Mode.BUTTERFLY and np.all(np.isfinite(app.state))

    app.post(Action.TOGGLE_MUSIC)
    run(app, 1 / 60)
    assert fake.stopped and app.music is None and app.fx.hue == 0.0
    assert len(os.listdir(app.cfg.screenshot_dir)) == 1


def test_drawing_machine_writes_the_song_title(app):
    from chaos_pendulum import drawing

    app.nowplaying_factory = FakeNowPlaying
    app.post(Action.TOGGLE_DRAW)
    run(app, 1 / 60)
    assert app.mode is Mode.DRAW and app.drawn_track.title == "Test Song"
    machine = app.machine
    assert machine.phase == "draw" and len(machine.coefficients) == drawing.ARMS

    run(app, 3.0)
    assert 0.1 < machine.progress < 1.0
    # The pen is the end of the chain of arms, and it sits on the drawing's curve.
    pen = drawing.arms(machine.coefficients, machine.t)[-1]
    assert np.min(np.abs(machine.drawing.curve - pen)) < 1e-3

    app.post(Action.SCREENSHOT)
    app.music_factory = FakeMusic  # music speeds the pen up and adds the beat effects
    app.post(Action.TOGGLE_MUSIC)
    run(app, 15.0)
    assert machine.generation >= 1  # finished, held, and started drawing it again
    assert len(app.fx.sparks)

    import dataclasses

    old = machine.drawing
    app.nowplaying.track = dataclasses.replace(app.nowplaying.track, title="Next Song")
    for _ in range(120):  # its drawings are built in the background
        run(app, 1 / 60)
        if machine.drawing is not old:
            break
    assert machine.phase == "morph" and app.drawn_track.title == "Next Song"  # a new song morphs the arms
    run(app, 2.0)
    assert machine.phase == "draw" and machine.drawing.curve[0] == pytest.approx(drawing.arms(machine.coefficients, machine.start)[-1])

    app.post(Action.TOGGLE_DRAW)
    run(app, 1 / 60)
    assert app.mode is Mode.SINGLE
    assert len(os.listdir(app.cfg.screenshot_dir)) == 1


def test_shortcuts_work_on_non_latin_keyboard_layouts(app):
    import pygame

    def press(key, scancode):
        return app.pygame_input.translate(pygame.event.Event(pygame.KEYDOWN, key=key, scancode=scancode, mod=0), (800, 600))

    # Persian layout: the B key types "ذ"; it still means butterfly.
    assert press(ord("ذ"), pygame.KSCAN_B) == [Action.TOGGLE_BUTTERFLY]
    assert press(ord("۱"), pygame.KSCAN_1) == [Action.SINGLE]  # Persian digit one
    # Latin layouts go by the label: on AZERTY the key in the US "A" spot types "q", which is unbound.
    assert press(pygame.K_q, pygame.KSCAN_A) == []
    assert press(pygame.K_a, pygame.KSCAN_Q) == [Action.TOGGLE_MUSIC]


def test_pendulum_band_plays_each_part_on_its_own_pendulum(app):
    from chaos_pendulum import music
    from chaos_pendulum.band import VOICES

    app.music_factory = FakeMusic
    app.post(Action.TOGGLE_BAND)  # also turns music on
    run(app, 1 / 60)
    assert app.mode is Mode.BAND and app.music is not None
    # Side by side, one shared scale: the bass pendulum hangs longest, the treble one shortest.
    reaches = [view.reach for view in app.band_views]
    assert reaches[0] > reaches[1] > reaches[2]
    assert app.band_views[0].pivot[0] < app.band_views[1].pivot[0] < app.band_views[2].pivot[0]

    run(app, 12.0)
    e = music.normalized_energy(app.band.state, app.band.params)
    assert e[0] > e[2] > music.QUIET_ENERGY  # loud bass: wildest; quieter treble: calmer, but moving
    assert all(len(trail.points) > 100 for trail in app.band_trails)
    assert len(app.fx.sparks)
    app.post(Action.SCREENSHOT)
    run(app, 1 / 60)

    app.post(Action.TOGGLE_BAND)
    run(app, 1 / 60)
    assert app.mode is Mode.SINGLE and len(VOICES) == 3
    assert len(os.listdir(app.cfg.screenshot_dir)) == 1


def test_portrait_exposes_the_paths_and_develops_a_picture(app):
    import pygame

    from chaos_pendulum import render

    portrait = render.Portrait((200, 100))
    t = np.linspace(0, 2 * np.pi, 400)
    circle = np.stack([100 + 30 * np.cos(t), 50 + 30 * np.sin(t)], axis=1)
    for loop in range(3):  # going round again builds up the light
        portrait.add(0, circle, np.tile([1.0, 0.2, 0.2], (len(t), 1)))
    portrait.add(1, np.array([[10.0, 10.0], [190.0, 90.0]]), np.ones((2, 3)))  # a jump, not a line
    light = portrait.light.reshape(100, 200, 3)
    yy, xx = np.nonzero(light.sum(axis=2) > 0.5)
    assert np.all(np.abs(np.hypot(xx - 100, yy - 50) - 30) < 2)  # only the circle is lit
    assert light[:, :, 0].max() > 2 * light[:, :, 1].max()  # in its own colour

    picture = portrait.image("Test Song", "The Pendulums")
    assert picture.get_size() == (200, 100)
    assert max(picture.get_at((130, 50))[:3]) > 150  # bright on the path


def test_a_song_portrait_is_saved_when_the_song_changes(app):
    import dataclasses

    app.music_factory = FakeMusic
    app.nowplaying_factory = FakeNowPlaying
    app.post(Action.TOGGLE_BAND)
    run(app, 22.0)
    assert app.portrait.seconds > 20.0 and app.portrait.light.sum() > 0
    app.nowplaying.track = dataclasses.replace(app.nowplaying.track, title="Next Song")
    run(app, 1 / 60)
    saved = os.listdir(app.cfg.screenshot_dir)
    assert len(saved) == 1 and saved[0].startswith("portrait_test_song_")
    assert app.portrait.seconds < 1.0  # the next song's portrait has begun

    app.post(Action.TOGGLE_MUSIC)  # too short to keep
    run(app, 1 / 60)
    assert len(os.listdir(app.cfg.screenshot_dir)) == 1
