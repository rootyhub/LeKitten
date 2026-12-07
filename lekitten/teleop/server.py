"""The web server in front of the engine.

Now: listens only on this laptop (127.0.0.1); the page in page.html is the owner's control panel.
Later (remote teleop): add logins in `allowed()`, give visitors a "web" InputSource, and serve a
visitor page. The engine, safety rules and recording stay as they are; a visitor never gets more
than the commands their role allows.

Routes
  GET  /                      control panel
  GET  /api/state             engine state (polled ~5x a second)
  GET  /api/checks            pre-flight checks (arms, relay, cameras)
  POST /api/cmd               {"action": "start" | "end" | "redo" | ... }
  POST /api/new_sitting       after 'Stop for today': connect the robot again (fresh engine)
  POST /api/cameras/restart   'Reconnect cameras': reopen both camera readers (not during an episode)
  POST /api/meta              {"driver": ..., "note": ...}
  GET  /api/episodes          the episode log
  POST /api/episodes/{n}      {"kept": true|false|null, "stars": 1..5|null}
  GET  /stream/{overhead|wrist}   live camera (MJPEG)
  GET  /review/{file}         preview videos
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

from aiohttp import web

from .engine import Engine

PAGE = Path(__file__).with_name("page.html")
BOOT = str(time.time())   # this run of the recorder program
OWNER_ACTIONS = {"practice", "idle", "to_reset", "start", "end", "redo", "laser_off", "laser_on", "laser_toggle", "save_reset_pose",
                 "invert_trigger", "stop",
                 "rom_start", "rom_save", "rom_cancel", "rom_clear", "touch_record", "touch_undo", "touch_save", "touch_clear",
                 "illegal_mark", "illegal_delete", "illegal_clear"}


def allowed(request: web.Request, action: str) -> bool:
    """Who may do what. Today: only someone on this laptop, and they may do everything.
    Remote teleop will check a login here and limit visitors to driving + laser."""
    return request.remote in ("127.0.0.1", "::1") and action in OWNER_ACTIONS | {"meta", "review", "new_sitting", "restart_cameras"}


class Recorder:
    """Holds the current engine. 'Stop for today' ends an engine (robot released) but the web server
    stays up, so the Review tab keeps working; new_sitting() builds a fresh engine from `build`."""
    def __init__(self, build):
        self.build = build
        self.lock = threading.Lock()
        self.connecting = False
        self.engine: Engine = build()

    def new_sitting(self) -> bool:
        with self.lock:
            if self.connecting or self.engine.state != "stopped" or self.engine.thread.is_alive():
                return False
            self.connecting = True
        try:
            self.engine = self.build()
        finally:
            self.connecting = False
        return True


def make_app(rec: Recorder) -> web.Application:
    app = web.Application()

    async def page(_):
        return web.FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    async def state(_):
        snap = rec.engine.snapshot()
        snap["connecting"] = rec.connecting
        snap["boot"] = BOOT   # changes when the recorder program restarts: the page reloads itself
        return web.json_response(snap)

    async def checks(_):
        if rec.engine.state == "stopped":   # robot released: don't touch closed hardware
            return web.json_response([{"part": "Robot", "ok": False,
                                       "detail": "released (stopped). Press 'Start new sitting' to connect again."}])
        return web.json_response(await asyncio.to_thread(rec.engine.rig.checks))

    async def restart_cameras(request):
        if not allowed(request, "restart_cameras"):
            raise web.HTTPForbidden(text="not allowed")
        if rec.engine.state in ("recording", "ending"):
            return web.json_response({"ok": False, "error": "Not during an episode: the video would have a gap."})
        try:
            await asyncio.to_thread(rec.engine.rig.restart_cameras)
        except Exception as e:
            return web.json_response({"ok": False, "error": f"{type(e).__name__}: {e}"})
        return web.json_response({"ok": True})

    async def new_sitting(request):
        if not allowed(request, "new_sitting"):
            raise web.HTTPForbidden(text="not allowed")
        try:
            ok = await asyncio.to_thread(rec.new_sitting)
        except BaseException as e:   # e.g. an arm unplugged: say so on the page, keep the server up
            return web.json_response({"ok": False, "error": f"{type(e).__name__}: {e}"})
        return web.json_response({"ok": ok})

    async def cmd(request):
        body = await request.json()
        action = body.get("action", "")
        if not allowed(request, action):
            raise web.HTTPForbidden(text="not allowed")
        extra = {k: body[k] for k in ("index", "note") if k in body}   # e.g. which illegal pose to delete
        rec.engine.send(action, **extra)
        return web.json_response({"ok": True})

    async def meta(request):
        if not allowed(request, "meta"):
            raise web.HTTPForbidden(text="not allowed")
        rec.engine.send("meta", **(await request.json()))
        return web.json_response({"ok": True})

    async def episodes(_):
        return web.json_response(rec.engine.store.episodes()[::-1])

    async def review(request):
        if not allowed(request, "review"):
            raise web.HTTPForbidden(text="not allowed")
        body = await request.json()
        changes = {k: body[k] for k in ("kept", "stars") if k in body}
        return web.json_response(rec.engine.store.review(int(request.match_info["n"]), changes))

    async def stream(request):
        cam = request.match_info["cam"]
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame",
                                           "Cache-Control": "no-store"})
        await resp.prepare(request)
        last = None
        engine = rec.engine   # this stream belongs to this sitting; the page reconnects for the next one
        try:
            while engine.state != "stopped":
                buf = engine.jpeg.get(cam)
                if buf is not None and buf is not last:
                    last = buf
                    await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf + b"\r\n")
                await asyncio.sleep(0.08)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return resp

    async def video(request):
        name = request.match_info["file"]
        path = rec.engine.store.review_dir / name
        if not name.endswith(".mp4") or "/" in name or not path.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    app.add_routes([web.get("/", page), web.get("/api/state", state), web.get("/api/checks", checks),
                    web.post("/api/cmd", cmd), web.post("/api/new_sitting", new_sitting), web.post("/api/cameras/restart", restart_cameras), web.post("/api/meta", meta), web.get("/api/episodes", episodes),
                    web.post(r"/api/episodes/{n:\d+}", review), web.get("/stream/{cam}", stream),
                    web.get("/review/{file}", video)])
    return app
