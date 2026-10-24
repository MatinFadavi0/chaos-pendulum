import numpy as np
import pytest

from chaos_pendulum import music, physics
from chaos_pendulum.music import RATE, Analyzer, MusicFrame
from chaos_pendulum.physics import Params

FRAME = RATE // 60  # samples per app frame


def kick_track(seconds: float, bpm: float = 120.0, seed: int = 0):
    """A kick drum on every beat (pitch-dropping sine thump) over quiet hiss."""
    rng = np.random.default_rng(seed)
    out = 0.01 * rng.standard_normal(int(seconds * RATE))
    kicks = np.arange(0.0, seconds, 60.0 / bpm)
    for start in kicks:
        i = int(start * RATE)
        t = np.arange(min(int(0.25 * RATE), out.size - i)) / RATE
        phase = 2 * np.pi * np.cumsum(50.0 + 100.0 * np.exp(-30.0 * t)) / RATE
        out[i : i + t.size] += 0.8 * np.sin(phase) * np.exp(-12.0 * t)
    return out.astype(np.float32), kicks


def listen(analyzer: Analyzer, samples: np.ndarray) -> list[tuple[float, MusicFrame]]:
    """Feed audio one app frame at a time, like the capture thread + main loop do."""
    frames = []
    for i in range(0, samples.size, FRAME):
        analyzer.feed(samples[i : i + FRAME])
        frames.append(((i + FRAME) / RATE, analyzer.take()))
    return frames


def test_silence_is_silent():
    frames = listen(Analyzer(), np.zeros(3 * RATE, np.float32))
    _, last = frames[-1]
    assert last.level == 0 and last.bass == 0 and last.bpm is None
    assert all(f.beat == 0 and not any(f.hits) for _, f in frames)


def test_finds_every_kick_and_the_tempo():
    samples, kicks = kick_track(12.0, bpm=120.0)
    frames = listen(Analyzer(), samples)
    beats = np.array([t for t, f in frames if f.beat > 0 and t > 2.0])
    expected = kicks[(kicks >= 2.0) & (kicks < 11.9)]
    assert len(beats) == len(expected)
    # Each beat is reported within a frame or so of its kick (FFT window + one hop of peak picking).
    lag = beats - expected
    assert np.all((lag > 0) & (lag < 0.07))
    assert frames[-1][1].bpm == pytest.approx(120.0, abs=2.0)
    assert frames[-1][1].level > 0.5


def test_bands_follow_pitch():
    t = np.arange(2 * RATE) / RATE
    low = listen(Analyzer(), (0.5 * np.sin(2 * np.pi * 60.0 * t)).astype(np.float32))[-1][1]
    high = listen(Analyzer(), (0.5 * np.sin(2 * np.pi * 6000.0 * t)).astype(np.float32))[-1][1]
    assert low.bass > 0.9 and low.treble < 0.1
    assert high.treble > 0.9 and high.bass < 0.1


def test_hits_land_in_their_own_band():
    """Kicks on the beat, hi-hats on the off-beats: each shows up in its own band."""
    samples, kicks = kick_track(10.0, bpm=120.0)
    rng = np.random.default_rng(1)
    hats = kicks + 0.25
    for start in hats[hats < 9.9]:
        i = int(start * RATE)
        n = int(0.05 * RATE)
        noise = np.diff(rng.standard_normal(n + 1))  # differenced noise: mostly treble
        samples[i : i + n] += (0.3 * noise * np.exp(-np.arange(n) / (0.01 * RATE))).astype(np.float32)
    frames = listen(Analyzer(), samples)
    bass_hits = np.array([t for t, f in frames if f.hits[0] > 0 and t > 2.0])
    treble_hits = np.array([t for t, f in frames if f.hits[2] > 0 and t > 2.0])
    assert all(f.beat == f.hits[0] for _, f in frames)
    # Bass hits on the kicks, treble hits on the hats (each within a frame or so).
    assert np.all(np.min(np.abs(bass_hits[:, None] - (kicks + 0.03)[None, :]), axis=1) < 0.05)
    assert np.all(np.min(np.abs(treble_hits[:, None] - (hats + 0.03)[None, :]), axis=1) < 0.05)
    assert len(treble_hits) >= 14


def test_energy_follows_the_music():
    p = Params()
    rng = np.random.default_rng(0)
    state = physics.make_state([0.3, 0.3 + 1e-6], 0.4)  # a batch of two, like butterfly mode
    loud = MusicFrame(level=1.0, bass=0.5)
    for _ in range(20 * 60):  # 20 s of a loud song
        state = physics.simulate(music.drive(state, p, loud, 1 / 60, rng), 1 / 240, 4, p)
    e = music.normalized_energy(state, p)
    assert np.all(e > 1.0)  # past the flip threshold (2/3 for equal arms): wild
    assert np.all(e < 1.15 * music.target_energy(loud))

    silence = MusicFrame()
    for _ in range(10 * 60):
        state = physics.simulate(music.drive(state, p, silence, 1 / 60, rng), 1 / 240, 4, p)
    e = music.normalized_energy(state, p)
    assert np.all(e < 2 * music.QUIET_ENERGY)  # calmed down to a lazy sway
    assert np.all(np.isfinite(state))


def test_a_beat_kicks_a_resting_pendulum():
    p = Params()
    state = physics.make_state(0.0, 0.0)
    kicked = music.drive(state, p, MusicFrame(level=0.5, beat=1.0), 1 / 60, np.random.default_rng(0))
    assert abs(kicked[3]) > 1.0 and abs(kicked[1]) > 0.5
    assert np.array_equal(kicked[[0, 2]], state[[0, 2]])  # an impulse: angles unchanged
