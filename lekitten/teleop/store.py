"""Where teleop recordings go: one growing LeRobot dataset, an episode log, and preview videos.

    datasets/<name>/                  the LeRobot dataset (training reads this)
    datasets/<name>/lekitten_episodes.jsonl   one line per episode: who drove, input, note, length,
                                              laser-on share, and the review choice (keep/drop, stars)
    datasets/<name>/review/ep_000012.mp4      small side-by-side preview for the review page

Each sitting adds to the same dataset (LeRobot's resume). Everything stays in datasets/, which
is git-ignored: these are videos of the owner's home.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .inputs import ARM_JOINTS

STATE_NAMES = [*ARM_JOINTS, "laser.on"]
TASK = "Play with the cats: lead them around with the laser dot."
PREVIEW_W, PREVIEW_H = 320, 240


def features(h: int, w: int) -> dict:
    img = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    vec = {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)}
    return {"observation.state": vec, "action": dict(vec),
            "observation.images.overhead": dict(img), "observation.images.wrist": dict(img)}


class Store:
    def __init__(self, root: Path, fps: int, width: int, height: int, robot_type: str):
        self.root, self.fps, self.w, self.h, self.robot_type = Path(root), fps, width, height, robot_type
        self.ds = None
        self.log_path = self.root / "lekitten_episodes.jsonl"
        self.review_dir = self.root / "review"
        self._preview = None
        self._frames = 0
        self._laser_frames = 0

    # --- dataset -----------------------------------------------------------------
    def open(self) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        repo_id = f"local/{self.root.name}"
        if (self.root / "meta" / "info.json").exists():
            info = json.loads((self.root / "meta" / "info.json").read_text())
            if info.get("fps") != self.fps:
                raise SystemExit(f"{self.root} was recorded at {info.get('fps')} fps, not {self.fps}. "
                                 "Use a different --dataset name.")
            names = info["features"]["action"].get("names")
            if list(names) != STATE_NAMES:
                raise SystemExit(f"{self.root} has different action names {names}. Use a different --dataset name.")
            self.ds = LeRobotDataset.resume(repo_id, root=self.root, streaming_encoding=True, image_writer_threads=4)
        else:
            self.ds = LeRobotDataset.create(repo_id=repo_id, fps=self.fps, root=self.root,
                                            robot_type=self.robot_type, features=features(self.h, self.w),
                                            use_videos=True, image_writer_threads=4, streaming_encoding=True)
        self.review_dir.mkdir(parents=True, exist_ok=True)

    @property
    def next_index(self) -> int:
        return self.ds.meta.total_episodes

    def begin(self) -> None:
        self._frames = self._laser_frames = 0
        path = self.review_dir / f"ep_{self.next_index:06d}.mp4"
        self._preview_path = path
        self._preview = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{PREVIEW_W * 2}x{PREVIEW_H}", "-r", str(self.fps), "-i", "-",
             "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "28", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def add(self, state: np.ndarray, action: np.ndarray, overhead: np.ndarray, wrist: np.ndarray) -> None:
        self.ds.add_frame({"observation.state": state.astype(np.float32), "action": action.astype(np.float32),
                           "observation.images.overhead": overhead, "observation.images.wrist": wrist,
                           "task": TASK})
        self._frames += 1
        self._laser_frames += int(state[-1] > 0.5)
        if self._preview is not None:
            import cv2
            small = np.concatenate([cv2.resize(overhead, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA),
                                    cv2.resize(wrist, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)], axis=1)
            try:
                self._preview.stdin.write(small.tobytes())
            except BrokenPipeError:
                self._preview = None

    def _close_preview(self) -> None:
        if self._preview is not None:
            self._preview.stdin.close()
            self._preview.wait()
            self._preview = None

    def save(self, meta: dict) -> dict:
        idx = self.next_index
        self.ds.save_episode()
        self._close_preview()
        row = {"episode": idx, "frames": self._frames, "seconds": round(self._frames / self.fps, 1),
               "laser_on": round(self._laser_frames / max(1, self._frames), 3),
               "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"), "kept": None, "stars": None,
               "preview": f"ep_{idx:06d}.mp4", **meta}
        with self.log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def discard(self) -> None:
        self.ds.clear_episode_buffer()
        self._close_preview()
        if getattr(self, "_preview_path", None) and self._preview_path.exists():
            self._preview_path.unlink()

    def finalize(self) -> None:
        self._close_preview()
        if self.ds is not None:
            self.ds.finalize()

    # --- episode log (review choices) ------------------------------------------------
    def episodes(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        return [json.loads(line) for line in self.log_path.read_text().splitlines() if line.strip()]

    def review(self, episode: int, changes: dict) -> dict:
        """changes may hold 'kept' (True / False / None = undecided) and 'stars' (1-5, or None)."""
        rows = self.episodes()
        hit = None
        for r in rows:
            if r["episode"] == episode:
                for k in ("kept", "stars"):
                    if k in changes:
                        r[k] = changes[k]
                hit = r
        tmp = self.log_path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.replace(self.log_path)
        return hit or {}

    def totals(self) -> dict:
        rows = self.episodes()
        sec = lambda rs: round(sum(r["seconds"] for r in rs), 1)
        return {"episodes": len(rows), "seconds": sec(rows),
                "kept_seconds": sec([r for r in rows if r.get("kept") is not False]),
                "dropped": sum(r.get("kept") is False for r in rows)}
