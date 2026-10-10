"""Music mode: listen to whatever the laptop is playing and let it drive the pendulum.

``SystemAudio`` records the default output's *monitor* (the sound going to the speakers)
with ``parec`` (PulseAudio / PipeWire-Pulse) or ``pw-record`` (PipeWire) in a background
thread. ``Analyzer`` turns the samples into loudness, bass/mid/treble envelopes, a
log-spaced spectrum, beats and a tempo estimate. ``drive`` feeds those into the physics.

No pygame here; the visuals live in ``render.MusicFX``.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from chaos_pendulum import physics
from chaos_pendulum.physics import Params

RATE = 44100
HOP = 512  # analysis step, ~86 per second
WINDOW = 2048  # FFT size, ~46 ms
BANDS = 48  # spectrum bands, log-spaced


@dataclass(frozen=True)
class MusicFrame:
    """What the music is doing right now. Levels are in [0, 1] and auto-gained, so the
    system volume does not matter."""

    level: float = 0.0
    bass: float = 0.0
    mid: float = 0.0
    treble: float = 0.0
    spectrum: np.ndarray = field(default_factory=lambda: np.zeros(BANDS))
    beat: float = 0.0  # strength of the strongest beat since the previous frame; 0 = none
    bpm: float | None = None


def _unit(db, peak_db, range_db):
    """Map decibels onto [0, 1]: ``range_db`` below ``peak_db`` is 0, the peak is 1."""
    return np.clip((np.asarray(db) - peak_db) / range_db + 1.0, 0.0, 1.0)


class Analyzer:
    """Streaming music features. ``feed`` samples from any thread, ``take`` the latest features.

    Every ``HOP`` samples it runs an FFT over the last ``WINDOW`` samples. Loudness, the
    three envelopes and the spectrum are each measured against their own slowly falling
    recent peak (automatic gain). Beats are peaks in the spectral flux of the low end (kick
    drums, bass notes) that stand out from the last ~1.5 s; the tempo comes from the
    autocorrelation of the broadband flux.
    """

    SILENCE_DB = -60.0  # RMS below this counts as no music
    LEVEL_RANGE_DB = 20.0  # loudness range mapped onto level 0..1, below the recent peak
    LEVEL_FLOOR_DB = -20.0  # ... but the reference never drops below this, so quiet music stays calm
    LEVEL_SMOOTHING = 0.3  # seconds; level follows loudness, not individual drum hits
    LEVEL_FALL_DB = 1.0  # dB per second the level's gain forgets a loud passage (a quiet verse stays quiet)
    ENVELOPE_RANGE_DB = 18.0
    SPECTRUM_RANGE_DB = 28.0
    PEAK_FALL_DB = 3.0  # dB per second the other gains forget
    RELEASE = 0.15  # seconds for the bass/mid/treble envelopes to fall back
    BEAT_THRESHOLD = 1.5  # beats are flux peaks this many standard deviations above the mean
    MIN_BEAT_GAP = 0.22  # seconds, caps detection at ~270 BPM
    FLUX_HISTORY = 1.5  # seconds of flux the beat threshold adapts to
    TEMPO_HISTORY = 6.0  # seconds of flux used for the tempo estimate
    TEMPO_EVERY = 0.5  # seconds between tempo estimates
    TEMPO_RANGE = (78.0, 156.0)  # BPM; one octave, so double/half tempo can't both match

    def __init__(self, rate: int = RATE) -> None:
        self.rate = rate
        self.hop_seconds = HOP / rate
        self._lock = threading.Lock()
        self._window = np.hanning(WINDOW)
        self._norm = 2.0 / self._window.sum()  # a full-scale sine has amplitude 1
        self._signal = np.zeros(WINDOW)
        self._pending = np.zeros(0)

        freqs = np.fft.rfftfreq(WINDOW, 1.0 / rate)
        self._ranges = [(freqs >= lo) & (freqs < hi) for lo, hi in ((30, 160), (160, 2000), (2000, 16000))]
        self._low = (freqs >= 30) & (freqs < 250)
        self._broad = (freqs >= 30) & (freqs < 8000)
        edges = np.round(np.geomspace(50.0, 14000.0, BANDS + 1) / freqs[1]).astype(int)
        for i in range(1, edges.size):  # every band at least one FFT bin wide
            edges[i] = max(edges[i], edges[i - 1] + 1)
        self._edges = edges

        self.time = 0.0  # seconds of audio analysed
        self._hops = 0
        self._peak_db = -30.0
        self._mean_square = 0.0
        self._range_peak_db = np.full(3, -40.0)
        self._band_peak_db = np.full(BANDS, -50.0)
        self._level = 0.0
        self._envelopes = np.zeros(3)
        self._spectrum = np.zeros(BANDS)
        self._prev_log = np.zeros(freqs.size)
        self._flux = (0.0, 0.0)  # the two most recent low-end flux values
        self._flux_history: deque[float] = deque(maxlen=round(self.FLUX_HISTORY / self.hop_seconds))
        self._tempo_flux: deque[float] = deque(maxlen=round(self.TEMPO_HISTORY / self.hop_seconds))
        self._last_beat = -math.inf
        self._beat = 0.0
        self._bpm: float | None = None

    def feed(self, samples) -> None:
        """Add mono samples in [−1, 1], any number at a time, and analyse each complete hop."""
        with self._lock:
            pending = np.concatenate([self._pending, np.asarray(samples, np.float64).ravel()])
            hops = pending.size // HOP
            for k in range(hops):
                self._analyse(pending[k * HOP : (k + 1) * HOP])
            self._pending = pending[hops * HOP :]

    def take(self) -> MusicFrame:
        """The latest features. Beats are reported once: the next ``take`` starts from zero."""
        with self._lock:
            frame = MusicFrame(self._level, *map(float, self._envelopes), self._spectrum.copy(), self._beat, self._bpm)
            self._beat = 0.0
        return frame

    def _analyse(self, hop: np.ndarray) -> None:
        dt = self.hop_seconds
        self.time += dt
        self._hops += 1
        fall = self.PEAK_FALL_DB * dt
        self._signal[:-HOP] = self._signal[HOP:]
        self._signal[-HOP:] = hop
        amp = np.abs(np.fft.rfft(self._signal * self._window)) * self._norm
        power = amp * amp

        mean_square = float(np.mean(hop * hop))
        silent = 10.0 * math.log10(mean_square + 1e-20) < self.SILENCE_DB
        self._mean_square += (mean_square - self._mean_square) * (1.0 - math.exp(-dt / self.LEVEL_SMOOTHING))
        db = 10.0 * math.log10(self._mean_square + 1e-20)
        if not silent:  # the automatic gain holds still through silence
            self._peak_db = max(db, self._peak_db - self.LEVEL_FALL_DB * dt)
        reference = max(self._peak_db, self.LEVEL_FLOOR_DB)
        self._level = 0.0 if silent else float(_unit(db, reference, self.LEVEL_RANGE_DB))

        # Bass / mid / treble: jump up instantly, fall back over RELEASE.
        range_db = 10.0 * np.log10(np.array([power[m].sum() for m in self._ranges]) + 1e-20)
        if not silent:
            self._range_peak_db = np.maximum(range_db, self._range_peak_db - fall)
        hit = 0.0 if silent else _unit(range_db, self._range_peak_db, self.ENVELOPE_RANGE_DB) ** 2
        self._envelopes = np.maximum(hit, self._envelopes * math.exp(-dt / self.RELEASE))

        # Spectrum: each band against its own recent peak, but never boosted more than 24 dB
        # above the loudest band, so bands with nothing in them stay dark.
        edges = self._edges
        band_db = 10.0 * np.log10(np.add.reduceat(power[: edges[-1]], edges[:-1]) / np.diff(edges) + 1e-20)
        if not silent:
            self._band_peak_db = np.maximum(band_db, self._band_peak_db - fall)
        reference = np.maximum(self._band_peak_db, self._band_peak_db.max() - 24.0)
        self._spectrum = np.zeros(BANDS) if silent else _unit(band_db, reference, self.SPECTRUM_RANGE_DB)

        # Spectral flux: how much louder each bin got, on a log scale relative to the gain.
        log_amp = np.log1p(10.0 * amp / 10.0 ** (self._peak_db / 20.0))
        rise = np.maximum(log_amp - self._prev_log, 0.0)
        self._prev_log = log_amp
        if silent:
            self._flux_history.clear()
            self._tempo_flux.clear()
            self._bpm = None
            return
        self._detect_beat(float(rise[self._low].sum()))
        self._tempo_flux.append(float(rise[self._broad].sum()))
        if self._hops % round(self.TEMPO_EVERY / dt) == 0:
            self._bpm = self._estimate_tempo()

    def _detect_beat(self, flux: float) -> None:
        """Peak-pick the low-end flux one hop late, against mean + k·std of the recent past."""
        before, candidate = self._flux
        history = self._flux_history
        if len(history) >= history.maxlen // 2:
            mean, std = float(np.mean(history)), float(np.std(history))
            beat_time = self.time - self.hop_seconds
            if (
                candidate > mean + self.BEAT_THRESHOLD * std
                and candidate >= before
                and candidate > flux
                and beat_time - self._last_beat >= self.MIN_BEAT_GAP
            ):
                self._last_beat = beat_time
                self._beat = max(self._beat, float(np.clip((candidate - mean) / (4.0 * std + 1e-9), 0.25, 1.0)))
        history.append(candidate)
        self._flux = (candidate, flux)

    def _estimate_tempo(self) -> float | None:
        """Tempo in BPM from the flux autocorrelation, with a gentle preference for ~115."""
        x = np.asarray(self._tempo_flux)
        if x.size < self._tempo_flux.maxlen // 2:
            return None
        x = x - x.mean()
        spectrum = np.fft.rfft(x, 2 * x.size)
        ac = np.fft.irfft(spectrum * np.conj(spectrum))[: x.size]
        if ac[0] <= 0:
            return None
        lo_bpm, hi_bpm = self.TEMPO_RANGE
        lags = np.arange(int(60.0 / hi_bpm / self.hop_seconds), int(60.0 / lo_bpm / self.hop_seconds) + 1)
        bpm = 60.0 / (lags * self.hop_seconds)
        score = ac[lags] / ac[0] * np.exp(-0.5 * (np.log2(bpm / 115.0) / 0.9) ** 2)
        i = int(np.argmax(score))
        if ac[lags[i]] / ac[0] < 0.05:
            return None
        lag = float(lags[i])
        if 0 < i < lags.size - 1:  # parabolic interpolation between lags
            a, b, c = ac[lags[i - 1]], ac[lags[i]], ac[lags[i + 1]]
            if a - 2 * b + c < 0:
                lag += 0.5 * (a - c) / (a - 2 * b + c)
        return 60.0 / (lag * self.hop_seconds)


class MusicInput(Protocol):
    """Something the app can listen to (``SystemAudio`` or a test double)."""

    status: str

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def take(self) -> MusicFrame: ...


class SystemAudio:
    """Records what the laptop is playing, in a background thread, and analyses it.

    Tries ``parec`` first, then ``pw-record``. ``source`` selects a PulseAudio/PipeWire
    source by name (e.g. a microphone); by default it is the monitor of the default output.
    """

    def __init__(self, source: str | None = None) -> None:
        self.source = source
        self.analyzer = Analyzer()
        self.status = "starting…"
        self.error = False
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def commands(self) -> list[list[str]]:
        rate = str(RATE)
        parec = ["parec", f"--device={self.source or '@DEFAULT_MONITOR@'}", "--format=float32le"]
        parec += [f"--rate={rate}", "--channels=1", "--latency-msec=20"]
        target = ["--target", self.source] if self.source else ["-P", "{ stream.capture.sink = true }"]
        pw_record = ["pw-record", "--raw", *target, "--rate", rate, "--channels", "1", "--format", "f32", "-"]
        return [parec, pw_record]

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="music-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def take(self) -> MusicFrame:
        return self.analyzer.take()

    def _unknown_source(self) -> bool:
        """PipeWire quietly records the microphone instead of a source it can't find; catch that."""
        if not self.source or shutil.which("pactl") is None:
            return False
        try:
            listing = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True, timeout=3).stdout
        except (OSError, subprocess.TimeoutExpired):
            return False
        return self.source not in {fields[1] for fields in (line.split("\t") for line in listing.splitlines()) if len(fields) > 1}

    def _run(self) -> None:
        if self._unknown_source():
            self.status = f"no source named {self.source!r} (see: pactl list short sources)"
            self.error = True
            return
        problems = []
        for cmd in self.commands():
            if shutil.which(cmd[0]) is None:
                problems.append(f"{cmd[0]} not found")
                continue
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except OSError as exc:
                problems.append(f"{cmd[0]}: {exc}")
                continue
            self._proc = proc
            if self._stop.is_set():
                proc.terminate()
                return
            self.status = f"waiting for audio from {cmd[0]}…"  # an unknown source makes parec wait silently
            got_audio = self._pump(proc, cmd[0])
            proc.wait()
            if self._stop.is_set():
                return
            message = proc.stderr.read().decode(errors="replace").strip().splitlines()
            problems.append(f"{cmd[0]}: {message[-1] if message else f'exited with code {proc.returncode}'}")
            if got_audio:  # it worked and then died: report rather than switch tools mid-song
                break
        self.status = "no audio: " + "; ".join(problems)
        self.error = True

    def _pump(self, proc: subprocess.Popen, name: str) -> bool:
        """Forward raw float32 samples to the analyser until the recorder exits."""
        fd = proc.stdout.fileno()
        leftover = b""
        got_audio = False
        while not self._stop.is_set():
            data = os.read(fd, 4096)
            if not data:
                break
            if not got_audio:
                got_audio = True
                self.status = f"listening via {name}"
            data = leftover + data
            usable = len(data) - len(data) % 4
            leftover = data[usable:]
            self.analyzer.feed(np.frombuffer(data[:usable], dtype="<f4"))
        return got_audio


# ---------------------------------------------------------------------- driving the physics

QUIET_ENERGY = 0.08  # silence: a lazy sway of about 25°
LOUD_ENERGY = 1.4  # full volume: well past the flip threshold (2/3 for equal arms)
BASS_ENERGY = 0.25  # extra on top while the bass hits
PUMP_TIME = 0.6  # seconds to close the energy gap when the music gets louder
CALM_TIME = 1.0  # ... and when it gets quieter
KICK = 2.4  # rad/s a full-strength beat adds to the outer arm (half that to the inner one)
MAX_OMEGA = 25.0


def normalized_energy(state: np.ndarray, p: Params) -> np.ndarray:
    """Energy in units of the potential well depth: 0 hangs still, 2 is both arms upright."""
    scale = physics.energy_scale(p)
    return (physics.energy(state, p) + scale) / scale


def target_energy(frame: MusicFrame) -> float:
    """How wild the music says the pendulum should be, as a normalized energy."""
    return QUIET_ENERGY + (LOUD_ENERGY - QUIET_ENERGY) * frame.level**2 + BASS_ENERGY * frame.bass


def drive(state: np.ndarray, p: Params, frame: MusicFrame, dt: float, rng: np.random.Generator) -> np.ndarray:
    """Push the pendulums along with the music for ``dt`` simulated seconds.

    A thermostat rescales the angular velocities so each pendulum's energy relaxes towards
    the music's target: silence gives a lazy sway, a loud chorus gives flips and whips.
    Every beat kicks both arms further in the direction they are already moving (a random
    one if they are still), fading out as the pendulum climbs past its target.
    """
    e = normalized_energy(state, p)
    target = target_energy(frame)
    gap = target - e
    relax = np.where(gap > 0, PUMP_TIME, CALM_TIME)
    factor = np.exp(np.clip(gap / np.maximum(e, 0.1), -1.0, 1.0) * dt / relax)
    out = state.copy()
    out[1] *= factor
    out[3] *= factor

    if frame.beat > 0:
        nudge = rng.choice((-1.0, 1.0))
        headroom = np.clip((1.15 - e / target) / 0.4, 0.0, 1.0)
        kick = KICK * frame.beat * headroom
        for row, share in ((1, 0.5), (3, 1.0)):
            w = out[row]
            direction = np.tanh(w / 0.5) + nudge * np.exp(-((w / 0.1) ** 2))
            out[row] = w + share * kick * direction
    out[[1, 3]] = np.clip(out[[1, 3]], -MAX_OMEGA, MAX_OMEGA)
    return out
