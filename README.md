# Chaos Pendulum

An interactive, real-time double pendulum that shows chaos theory visually: a single
pendulum with a glowing, speed-coloured trail; a **butterfly mode** where hundreds of
almost identical pendulums swing as one and then fly apart; a **chaos map** fractal
of how long each starting position takes to flip over; and a **music mode** where the
pendulum dances to whatever your laptop is playing; and a **drawing machine**, a chain of
spinning arms that writes the title of the song.

## Run

```bash
uv sync
uv run python -m chaos_pendulum                       # single pendulum
uv run python -m chaos_pendulum --mode butterfly -n 1000
uv run python -m chaos_pendulum --mode map --map-res 500
uv run python -m chaos_pendulum --music               # react to the music playing on the laptop
uv run python -m chaos_pendulum --mode draw --music   # spinning arms write the song title
uv run pytest
```

`uv` downloads and uses Python 3.12 (pinned in `.python-version`). Nothing is installed system-wide.

## Controls

| Input | Action |
| --- | --- |
| Mouse drag | Grab a bob and move it (physics pauses while held); release to fling it |
| `Space` | Pause / resume |
| `R` | Reset to a random high-energy start (recompute in map mode, redraw in draw mode) |
| `T` | Toggle trail (motion blur in butterfly mode) |
| `+` / `−` | Speed up / slow down simulation (×⅛ … ×4) |
| `G` | Cycle gravity: Earth, Moon, Mars, Jupiter |
| `B` | Butterfly mode on / off |
| `M` | Chaos map on / off |
| `A` | Music mode on / off |
| `D` | Drawing machine on / off |
| `1` | Back to a single pendulum |
| `S` | Save a screenshot to `screenshots/` |
| `H` | Toggle HUD (FPS, N, energy and energy drift) |
| `Esc` | Quit |

In map mode, hover a pixel to see its starting angles and flip time, and click it to launch
that pendulum.

Shortcuts follow the key labels on Latin layouts (QWERTY, AZERTY, …). On layouts that type
another script, such as Persian, they go by the key's position on a US keyboard instead,
so you don't have to switch layouts.

## Modes

**Single**: RK4 at a fixed `dt = 1/240 s` with several substeps per 60 FPS frame. Rendering
interpolates between physics steps, so slow motion stays smooth. The HUD shows energy drift
relative to the depth of the potential well. It stays below about 0.0005 % over 30 s of
chaotic motion.

**Butterfly** (`B`): 500 pendulums whose starting `θ1` differ by `1e-6` rad from their
neighbours (`--epsilon`). The spec's example of `1e-4` already starts as a visibly spread fan.
With `1e-6` the whole swarm starts within a fraction of a pixel and comes apart after about
2–5 s. The swarm is drawn by an additive NumPy rasterizer: while the rainbow-coloured
pendulums overlap they add up to white, and the colours separate as they diverge. On a
headless benchmark, drawing plus physics takes about 7 ms per frame at N = 500 and about
10 ms at N = 1000. Dragging in this mode moves the whole swarm, which re-synchronizes it.

**Chaos map** (`M`): every pixel is a start `(θ1, θ2) ∈ [−π, π]²` at rest (θ1 across, θ2 up).
All pixels are simulated together and coloured by the time until either arm flips over the
top (log scale, capped at `--map-t-max`). Starts with too little energy to ever flip are
skipped up front, and pixels leave the simulation as soon as they flip, so the map fills in
progressively. When it finishes it is saved as a PNG in `screenshots/`. For large renders,
use the standalone script:

```bash
uv run python -m chaos_pendulum.chaos_map --res 1000 --t-max 30 --out chaos_map.png
```

**Music** (`A`, or `--music`): the pendulum listens to whatever the laptop is playing. It
records the default output's monitor (the sound going to the speakers) with `parec` from
PulseAudio or PipeWire-Pulse, or with `pw-record` if `parec` is missing. The audio is only
analysed in memory. It is never saved or sent anywhere.

- **Motion.** Loudness sets how much energy the pendulum should have. Silence gives a lazy
  sway, a quiet verse wide swings, and a loud chorus flip after flip. A thermostat rescales
  the angular velocities towards that target, and every beat kicks both arms along their
  current motion. Loudness is auto-gained for loud tracks but measured against a −20 dBFS
  floor, so turning the music up makes the pendulum wilder.
- **Visuals.** A spectrum halo surrounds the pendulum's reach, with bass at the bottom and
  treble at the top. A glow behind the pivot swells with the bass. Every beat sends
  shockwaves from the pivot and the tip and throws sparks off the tip. The colour palette
  steps on each beat, so the trail keeps a record of the rhythm. In butterfly mode the
  whole swarm pulses with the bass.
- **Analysis.** A 2048-point FFT runs every 512 samples (about 86 times a second). Beats are
  peaks in the low-end spectral flux, and the tempo comes from the flux's
  autocorrelation. The HUD shows level, bass and BPM.

To listen to another source, such as a microphone, pass `--music-source NAME` with a name
from `pactl list short sources`.

**Drawing machine** (`D`, or `--mode draw`): a chain of 1201 arms joined end to end
writes the title of the song that's playing, with the artist underneath.

- **Why arms instead of a pendulum.** A real pendulum can't be steered to draw a chosen
  picture; that's chaos. A chain of arms that each spin at their own constant speed can
  (the trick from 3Blue1Brown's Fourier series video). Any closed path is a sum of
  circles, its Fourier series. Each term is one arm, spinning 0, ±1, ±2, … turns per
  drawing, and the end of the chain traces the path.
- **From text to arms.** The text is rendered, its letter outlines are traced and smoothed,
  and they are joined into one loop in writing order, lifting the pen between letters.
  That loop is turned into the arms with an FFT.
- **What you see.** Orbit circles surround the big arms, pendulum bobs sit at their
  joints, and the ink glows like neon. When the title is finished it stays up for a few
  seconds, then fades while the arms swing back to its start and draw it again. When the
  song changes, the arms morph into the new title.
- **With music mode on (`A`).** The pen speeds up with loudness and dashes forward on every
  beat, the ink changes colour with each beat, and the halo, shockwaves and sparks follow
  the pen.
- **Where the title comes from.** The current song comes from MPRIS, which Spotify,
  browsers, Telegram, VLC and most Linux players support, read with `busctl` (part of
  systemd).

## Layout

```
chaos_pendulum/
├── __main__.py   entry point, argument parsing
├── physics.py    equations of motion, vectorized RK4, energy, kinematics, IK (NumPy only)
├── render.py     pendulum, trail with bloom, swarm rasterizer, chaos map view, music effects,
│                 drawing machine, HUD
├── app.py        main loop, modes, dragging, event handling
├── events.py     input events + thread-safe queue (no pygame dependency)
├── chaos_map.py  flip-time fractal: incremental generator + CLI
├── music.py      speaker capture, beat/tempo/spectrum analysis, music-driven energy (no pygame)
├── nowplaying.py current song from MPRIS media players (no pygame)
├── drawing.py    drawing machine: text outlines → Fourier series → chain of spinning arms (no pygame)
└── config.py     defaults (masses, lengths, colours, dt, N, presets)
```

Physics state has shape `(4, *batch)` with rows `θ1, ω1, θ2, ω2`, so the same functions
handle one pendulum, N pendulums, or a whole image grid.

## Hooking up another input source (hand control)

Everything that changes the simulation goes through events in `chaos_pendulum.events`:
`Grab(x, y)`, `Move(x, y)`, `Release()`, `SpawnButterfly(n)` and `Action.*`. Positions are
normalized window coordinates (0–1, origin top-left), the same convention as MediaPipe
landmarks. The mouse is just one producer. Another producer can push events from its own
thread:

```python
import threading
from chaos_pendulum.app import App
from chaos_pendulum.config import Config
from chaos_pendulum.events import Grab, Move, Release, SpawnButterfly

app = App(Config())

def hand_tracker(post):
    for hand in track_hands():            # your webcam + MediaPipe loop
        x, y = 1 - hand.index_tip.x, hand.index_tip.y   # mirror for a selfie camera
        if hand.pinch_started:
            post(Grab(x, y))
        elif hand.pinching:
            post(Move(x, y))
        elif hand.pinch_ended:
            post(Release())
        if hand.open_palm_gesture:
            post(SpawnButterfly())

threading.Thread(target=hand_tracker, args=(app.post,), daemon=True).start()
app.run()   # pygame stays on the main thread
```

Alternatively, pass any object with a non-blocking `poll() -> list[Event]` method as
`App(config, sources=[tracker])`, and it will be polled once per frame on the main thread.
