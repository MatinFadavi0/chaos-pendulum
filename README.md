# Chaos Pendulum

[![tests](https://github.com/MatinFadavi0/chaos-pendulum/actions/workflows/tests.yml/badge.svg)](https://github.com/MatinFadavi0/chaos-pendulum/actions/workflows/tests.yml)

A real-time double pendulum that shows chaos theory, and measures it.

![500 pendulums a millionth of a radian apart fly apart, while a graph measures how fast](docs/butterfly.gif)

- **Single**: one pendulum with a glowing trail. Grab a bob and fling it. A **phase-space plot**
  (Poincaré section) fills in beside it: calm swings trace neat closed curves, wild ones spray
  dots everywhere, so you can see order turn into chaos. A faint **ghost** pendulum starts a
  millionth of a radian away and swings on top of it, until chaos pulls them apart.
- **Butterfly**: 500 pendulums that start a millionth of a radian apart, swing as one, then fly
  apart. A live graph shows the gap growing exponentially and measures how fast: the
  **Lyapunov exponent**.
- **Chain**: a real chain of 2 to 12 linked pendulums (full Lagrangian mechanics), far wilder
  than two.
- **Chaos map**: a fractal of how long each starting position takes to flip over. Press `L` for
  the **Lyapunov map** instead: how chaotic each start is, a dark island of order in a bright
  sea of chaos. Click a pixel to launch that pendulum.

## Run

```bash
uv sync
uv run python -m chaos_pendulum                       # single pendulum
uv run python -m chaos_pendulum --mode butterfly
uv run python -m chaos_pendulum --mode chain --links 8
uv run python -m chaos_pendulum --mode map
uv run python -m chaos_pendulum --mode lyapunov
uv run pytest
```

Needs [uv](https://docs.astral.sh/uv/); it fetches Python 3.12, NumPy and pygame-ce.

## Controls

| Key | Action |
| --- | --- |
| Mouse | Drag a bob, release to fling it |
| `Space` / `R` | Pause / reset |
| `+` / `−` | Simulation speed |
| `B` / `N` / `M` / `1` | Butterfly / chain / chaos map / single |
| `[` / `]` | Fewer / more links (chain) |
| `P` / `C` | Show plots / clear the phase-space dots |
| `L` | Flip-time map / Lyapunov map (map mode) |
| `O` | Ghost pendulum on / off |
| `G` / `T` / `H` | Gravity preset / trail / HUD |
| `S` / `Esc` | Screenshot / quit |

Keys work on any keyboard layout, including non-Latin ones such as Persian.

Run `uv run python -m chaos_pendulum --help` for all options.
