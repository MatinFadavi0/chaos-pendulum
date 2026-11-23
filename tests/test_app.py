"""Headless smoke tests driving the app purely through its event interface."""

import os
import threading

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pytest

from chaos_pendulum import physics
from chaos_pendulum.app import App, Mode
from chaos_pendulum.config import Config
from chaos_pendulum.events import Action, Grab, Move, Release, SpawnButterfly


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


def test_shortcuts_work_on_non_latin_keyboard_layouts(app):
    import pygame

    def press(key, scancode):
        return app.pygame_input.translate(pygame.event.Event(pygame.KEYDOWN, key=key, scancode=scancode, mod=0), (800, 600))

    # Persian layout: the B key types "ذ"; it still means butterfly.
    assert press(ord("ذ"), pygame.KSCAN_B) == [Action.TOGGLE_BUTTERFLY]
    assert press(ord("۱"), pygame.KSCAN_1) == [Action.SINGLE]  # Persian digit one
    # Latin layouts go by the label: on AZERTY the key in the US "M" spot types ",", which is unbound.
    assert press(pygame.K_COMMA, pygame.KSCAN_M) == []
    assert press(pygame.K_m, pygame.KSCAN_SEMICOLON) == [Action.TOGGLE_MAP]


def test_phase_space_fills_in_from_the_probe(app):
    app._set_single(physics.make_state(0.3, 0.42))
    run(app, 3.0)
    assert len(app.section.points) > 30  # the probe runs ahead much faster than real time
    colors = {c for _, _, c in app.section.points}
    app.post(Action.RESET)
    run(app, 2.0)
    assert {c for _, _, c in app.section.points} - colors  # a new run, a new colour
    app.post(Action.CLEAR_PLOT)
    run(app, 1 / 60)
    assert len(app.section.points) < 30


def test_butterfly_measures_how_fast_the_swarm_spreads(app):
    app._set_single(physics.make_state(2.0, 2.6))
    app.post(SpawnButterfly(200))
    run(app, 10.0)
    times, values = app.spread
    assert values[-1] > values[0] + 3
    assert app.spread_fit is not None and app.spread_fit[0] > 0.5
    app.post(Action.SCREENSHOT)
    run(app, 1 / 60)
    assert len(os.listdir(app.cfg.screenshot_dir)) == 1


def test_chain_mode(app):
    app.post(Action.TOGGLE_CHAIN)
    run(app, 1 / 60)
    assert app.mode is Mode.CHAIN and app.chain.links == 5
    app.post(Action.MORE_LINKS)
    app.post(Action.MORE_LINKS)
    run(app, 2.0)
    assert app.chain.links == 7 and len(app.chain_trail.points) > 100
    assert abs(app.chain.energy() - app.chain_energy0) / app.chain.energy_scale() < 1e-4
    app.post(Action.TOGGLE_CHAIN)
    run(app, 1 / 60)
    assert app.mode is Mode.SINGLE


def test_ghost_starts_a_millionth_away_and_splits_off(app):
    app._set_single(physics.make_state(2.0, 2.6))
    assert app.ghost[0] - app.state[0, 0] == pytest.approx(1e-6)
    run(app, 1.0)
    assert app.ghost_split is None and app._ghost_gap() < 1e-3  # together at first
    run(app, 14.0)
    assert app.ghost_split is not None and 1.0 < app.ghost_split < 15.0  # then apart: chaos
    assert "split after" in app._ghost_status()

    app._set_single(physics.make_state(0.3, 0.4))  # calm motion: the ghost never leaves
    run(app, 10.0)
    assert app.ghost_split is None and app._ghost_gap() < 1e-3


def test_l_switches_between_the_flip_and_lyapunov_maps(app):
    from chaos_pendulum.chaos_map import ChaosMap, LyapunovMap

    app.cfg.lyapunov_resolution = (24, 24)
    app.cfg.lyapunov_t_max = 2.0
    app.post(Action.TOGGLE_MAP)
    run(app, 1 / 60)
    assert isinstance(app.chaos_map, ChaosMap)
    app.post(Action.SWITCH_MAP)
    for _ in range(600):
        run(app, 1 / 60)
        if app.chaos_map.done:
            break
    assert isinstance(app.chaos_map, LyapunovMap) and app.chaos_map.done
    assert app.map_saved_to is not None and app.map_saved_to.name.startswith("lyapunov_map_24x24")
    assert any("λ ≈" in line for line in app._map_status()) or app.pointer is None
    app.post(Action.SWITCH_MAP)
    run(app, 1 / 60)
    assert isinstance(app.chaos_map, ChaosMap)
