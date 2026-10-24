"""Entry point: ``uv run python -m chaos_pendulum [options]``."""

from __future__ import annotations

import argparse

from chaos_pendulum.chaos_map import parse_resolution
from chaos_pendulum.config import Config
from chaos_pendulum.events import Action, SpawnButterfly
from chaos_pendulum.physics import Params


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = Config()
    p = argparse.ArgumentParser(prog="chaos_pendulum", description="Interactive double pendulum chaos visualizer.")
    p.add_argument("--mode", choices=["single", "butterfly", "map", "draw", "band"], default="single", help="starting mode")
    p.add_argument("-n", "--butterfly-n", type=int, default=defaults.butterfly_n, help="pendulums in butterfly mode")
    p.add_argument("--epsilon", type=float, default=defaults.butterfly_epsilon, help="butterfly θ1 step between neighbours (rad)")
    p.add_argument("--size", type=parse_resolution, default=(defaults.width, defaults.height), help="window WxH")
    p.add_argument("--fps", type=int, default=defaults.fps, help="target frame rate")
    p.add_argument("--g", type=float, default=defaults.params.g, help="gravity (m/s²)")
    p.add_argument("--m1", type=float, default=defaults.params.m1)
    p.add_argument("--m2", type=float, default=defaults.params.m2)
    p.add_argument("--l1", type=float, default=defaults.params.L1)
    p.add_argument("--l2", type=float, default=defaults.params.L2)
    p.add_argument("--map-res", type=parse_resolution, default=defaults.map_resolution, help="chaos map N or WxH")
    p.add_argument("--map-t-max", type=float, default=defaults.map_t_max, help="chaos map time cap (s)")
    p.add_argument("--music", action="store_true", help="start in music mode (react to what the laptop plays)")
    p.add_argument("--music-source", default=None, help="PulseAudio/PipeWire source for music mode (default: speaker monitor)")
    p.add_argument("--seed", type=int, default=None, help="random seed for resets")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = Config(
        params=Params(m1=args.m1, m2=args.m2, L1=args.l1, L2=args.l2, g=args.g),
        width=args.size[0],
        height=args.size[1],
        fps=args.fps,
        butterfly_n=args.butterfly_n,
        butterfly_epsilon=args.epsilon,
        map_resolution=args.map_res,
        map_t_max=args.map_t_max,
        music_source=args.music_source,
        seed=args.seed,
    )

    from chaos_pendulum.app import App  # imported late so --help works without opening a window

    app = App(config)
    if args.mode == "butterfly":
        app.post(SpawnButterfly())
    elif args.mode == "map":
        app.post(Action.TOGGLE_MAP)
    elif args.mode == "draw":
        app.post(Action.TOGGLE_DRAW)
    elif args.mode == "band":
        app.post(Action.TOGGLE_BAND)
    if args.music:
        app.post(Action.TOGGLE_MUSIC)
    app.run()


if __name__ == "__main__":
    main()
