# Chaos Pendulum

An interactive, real-time double pendulum that shows chaos theory visually: a single
pendulum with a glowing, speed-coloured trail; a **butterfly mode** where hundreds of
almost identical pendulums swing as one and then fly apart; and a **chaos map** fractal
of how long each starting position takes to flip over.

## Run

```bash
uv sync
uv run python -m chaos_pendulum                       # single pendulum
uv run python -m chaos_pendulum --mode butterfly -n 1000
uv run python -m chaos_pendulum --mode map --map-res 500
uv run pytest
```

`uv` downloads and uses Python 3.12 (pinned in `.python-version`). Nothing is installed system-wide.

## Controls

| Input | Action |
| --- | --- |
| Mouse drag | Grab a bob and move it (physics pauses while held); release to fling it |
| `Space` | Pause / resume |
| `R` | Reset to a random high-energy start (recompute in map mode) |
| `T` | Toggle trail (motion blur in butterfly mode) |
| `+` / `−` | Speed up / slow down simulation (×⅛ … ×4) |
| `G` | Cycle gravity: Earth, Moon, Mars, Jupiter |
| `B` | Butterfly mode on / off |
| `M` | Chaos map on / off |
| `1` | Back to a single pendulum |
| `S` | Save a screenshot to `screenshots/` |
| `H` | Toggle HUD (FPS, N, energy and energy drift) |
| `Esc` | Quit |

In map mode, hover a pixel to see its starting angles and flip time, and click it to launch
that pendulum.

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

## Layout

```
chaos_pendulum/
├── __main__.py   entry point, argument parsing
├── physics.py    equations of motion, vectorized RK4, energy, kinematics, IK (NumPy only)
├── render.py     pendulum, trail with bloom, swarm rasterizer, chaos map view, HUD
├── app.py        main loop, modes, dragging, event handling
├── events.py     input events + thread-safe queue (no pygame dependency)
├── chaos_map.py  flip-time fractal: incremental generator + CLI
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
