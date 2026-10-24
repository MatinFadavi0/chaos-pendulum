# Chaos Pendulum

A real-time double pendulum that shows chaos theory, and dances to the music playing on
your computer.

- **Single**: one pendulum with a glowing trail. Grab a bob and fling it.
- **Butterfly**: 500 pendulums that start a millionth of a radian apart, swing as one, then fly apart.
- **Chaos map**: a fractal of how long each starting position takes to flip over.
- **Music**: listens to your speakers. Loud songs make it flip wildly, quiet ones calm it, beats kick it.
- **Pendulum band**: three pendulums for the bass, mids and treble, each driven by its own part of the song.
- **Song portraits**: in music mode, every song leaves a long-exposure picture of the paths it drew, saved to `screenshots/` when the song ends.
- **Drawing machine**: a chain of 1201 spinning arms (a Fourier series) writes the title of the song that's playing.

## Run

```bash
uv sync
uv run python -m chaos_pendulum                     # single pendulum
uv run python -m chaos_pendulum --mode band         # pendulum band (play some music)
uv run python -m chaos_pendulum --mode draw --music # drawing machine
uv run pytest
```

Needs [uv](https://docs.astral.sh/uv/). Music modes need Linux with PipeWire or
PulseAudio (`parec` or `pw-record`). The drawing machine gets the song title from your
music player over MPRIS (`busctl`, part of systemd).

## Controls

| Key | Action |
| --- | --- |
| Mouse | Drag a bob, release to fling it |
| `Space` / `R` | Pause / reset |
| `+` / `−` | Simulation speed |
| `A` | Music on / off |
| `P` | Pendulum band |
| `D` | Drawing machine |
| `B` / `M` / `1` | Butterfly / chaos map / single |
| `G` / `T` / `H` | Gravity preset / trail / HUD |
| `S` / `Esc` | Screenshot / quit |

Keys work on any keyboard layout, including non-Latin ones such as Persian.

Run `uv run python -m chaos_pendulum --help` for all options.
