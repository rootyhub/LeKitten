"""Teleop recorder: a control page in your browser for recording training data.

    python -m lekitten.teleop                    # the real robot (follower + leader, both cameras, laser)
    python -m lekitten.teleop --backend sim      # test everything in the sim with a fake leader

Then open http://localhost:8765 in your browser. 'Stop for today' on the page releases the robot
(laser off, arms let go, cameras closed) but keeps the page up so you can still review; 'Start new
sitting' connects the robot again. Press Ctrl+C here to close the program. Recordings are saved
after every episode either way.

Recordings go to datasets/<--dataset>/ (git-ignored). Every sitting adds to the same dataset.
"""
from __future__ import annotations

import argparse

import socket
import webbrowser

from aiohttp import web

from lekitten.config import REPO, load_config

from .engine import Engine
from .server import Recorder, make_app
from .store import Store


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["sim", "real"], default="real")
    p.add_argument("--dataset", default=None, help="Folder under datasets/ (default: lekitten_teleop, or lekitten_teleop_sim)")
    p.add_argument("--room", default=None, help="Room in config.yaml (default: living_room)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="Don't open the page automatically")
    p.add_argument("--no-pose-checks", action="store_true",
                   help="Real only: skip the beam-direction checks (only if they wrongly block the laser)")
    p.add_argument("--seed", type=int, default=0, help="Sim only: fake leader and cat randomness")
    args = p.parse_args()

    # Only one recorder at a time: two would both try to drive the same arm.
    probe = socket.socket()
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # a just-closed recorder doesn't count
    try:
        probe.bind(("127.0.0.1", args.port))
    except OSError:
        raise SystemExit(f"A recorder is already running (port {args.port} is taken). "
                         f"Use that one at http://localhost:{args.port}, or stop it first.")
    finally:
        probe.close()

    cfg = load_config()
    t = cfg["shared"]["teleop"]
    room = args.room or "living_room"
    name = args.dataset or ("lekitten_teleop_sim" if args.backend == "sim" else "lekitten_teleop")

    def build() -> Engine:
        """Connect the robot (or sim) and make a fresh engine. Called again for every new sitting."""
        if args.backend == "sim":
            from .rig import make_sim
            rig, source, safety, settings, save = make_sim(cfg, room, seed=args.seed)
        else:
            from .rig import make_real
            rig, source, safety, settings, save = make_real(cfg, room, pose_checks=not args.no_pose_checks)
        store = Store(REPO / "datasets" / name, fps=t["fps"], width=cfg["shared"]["camera"]["width"],
                      height=cfg["shared"]["camera"]["height"], robot_type="so101_follower")
        engine = Engine(rig, source, safety, store, cfg, settings.get("reset_pose"), save, settings)
        engine.start()
        return engine

    holder = Recorder(build)

    url = f"http://localhost:{args.port}"
    print(f"\nRecorder running ({args.backend}). Open {url}\nRecordings: datasets/{name}/\n")
    if not args.no_browser:
        webbrowser.open(url)

    app = make_app(holder)

    async def on_shutdown(_):
        holder.engine.stop()

    app.on_shutdown.append(on_shutdown)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
