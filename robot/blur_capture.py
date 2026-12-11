"""Motion-blur capture runs for the camera on the flange (BlurTwist).

For each (twist, shutter, repeat) the arm makes one smooth rest-to-rest move whose camera-frame velocity peaks at the
requested twist in the middle of the move, and the shutter is fired there. Everything goes through the running
franka_ctl server (same planner, collision filter and deadman as the GUI); this script only holds the deadman while
a move runs and refuses any plan that is cut, altered or closer than --min-clear-mm to anything in the model.

    python robot/blur_capture.py --robot NAME --dry          # plan only, moves nothing
    python robot/blur_capture.py --robot NAME --twists pan --shutters 1/30 --reps 1 --speed-scale 0.3
    python robot/blur_capture.py --robot NAME                                   # the full set
    python robot/blur_capture.py --robot NAME --twists pan --shutters 1/30 --apertures 1.4,2.8,5.6,11,22   # aperture ladder
    python robot/blur_capture.py --robot NAME --burst 9                         # 9 short noisy frames from jittered poses + a clean one

Stop: Ctrl-C, the GUI's STOP, `touch ~/STOP_BLUR`, or the E-stop. Output: captures/blur/<session>/ (one JSON per
trial with the websocket robot log (`log`, about 8 Hz) and arm_node's own telemetry (`log_hi`, about 100 Hz, see
robot/state_log.py) around the exposure, plus the photo names in captures/<day>/).

Camera frame (model g_tcp): x image right, y image down, z along the lens; origin at the sensor, 62 mm out of the flange.
Twist names: pan = turn about y, tilt = about x, roll = about z, truck = along x, pedestal = along y, dolly = along z.
"""
import argparse
import asyncio
import json
import ssl
import sys
import time
from pathlib import Path

import numpy as np
import requests
import urllib3
import websockets
import yaml

import os
# ROOT: checkout of the robot control stack (web server, config/robots.yaml, config/secrets.yaml); captures go to ROOT/captures
ROOT = Path(os.environ.get("FRANKA_CTL", Path.home() / "franka_ctl"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blurtwist.kinematics import Arm, rot_err, rpy_xyz  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from state_log import HiLog  # noqa: E402

urllib3.disable_warnings()
STOP_FILE = Path.home() / "STOP_BLUR"
F_T_CAM = rpy_xyz([0, 0, np.pi / 2], [0, 0, 0.062])
W_PEAK, V_PEAK = np.deg2rad(15.0), 0.15            # rad/s, m/s: the simulated study's speeds
PEAK = 1.875                                        # min-jerk: peak speed / mean speed


def twists(seed: int = 0) -> dict:
    """12 camera-frame twists [v; w] at full scale: six pure ones and six seeded mixtures (unit direction each part)."""
    e = np.eye(3)
    out = {"pan": np.r_[0, 0, 0, W_PEAK * e[1]], "tilt": np.r_[0, 0, 0, W_PEAK * e[0]], "roll": np.r_[0, 0, 0, W_PEAK * e[2]],
           "truck": np.r_[V_PEAK * e[0], 0, 0, 0], "pedestal": np.r_[V_PEAK * e[1], 0, 0, 0], "dolly": np.r_[V_PEAK * e[2], 0, 0, 0]}
    rng = np.random.default_rng(seed)
    for i in range(6):
        v, w = rng.normal(size=3), rng.normal(size=3)
        out[f"mix{i + 1}"] = np.r_[V_PEAK * v / np.linalg.norm(v), W_PEAK * w / np.linalg.norm(w)]
    return out


def exp_se3(xi, s: float) -> np.ndarray:
    """Pose reached by following the body twist xi = [v; w] for s seconds."""
    v, w = xi[:3] * s, xi[3:] * s
    a = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    T = np.eye(4)
    if a < 1e-9:
        T[:3, 3] = v
        return T
    T[:3, :3] = np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K
    T[:3, 3] = (np.eye(3) + (1 - np.cos(a)) / a ** 2 * K + (a - np.sin(a)) / a ** 3 * K @ K) @ v
    return T


def screw_path(arm: Arm, q_c, xi, span_s: float, n: int = 31) -> np.ndarray:
    """Joint waypoints along T_c * exp(xi * s), s in [-span/2, span/2], solved outward from the centre posture."""
    T_c = arm.fk(q_c)
    S = np.linspace(-span_s / 2, span_s / 2, n)
    Q = np.zeros((n, 7))
    mid = n // 2
    Q[mid] = q_c
    for rng_ in (range(mid + 1, n), range(mid - 1, -1, -1)):
        q = np.array(q_c, float)
        for i in rng_:
            q, ok = arm.ik(T_c @ exp_se3(xi, S[i]), q, q_rest=q_c, margin=0.12)
            if not ok:
                raise RuntimeError(f"no IK solution at s = {S[i]:+.2f} s of the screw (reach or joint limit)")
            Q[i] = q
    if np.max(np.abs(np.diff(Q, axis=0))) > 0.1:
        raise RuntimeError("IK jumps along the screw (near a singularity)")
    return Q


def cam_twist(arm: Arm, q, dq) -> np.ndarray:
    """Camera-frame twist [v; w] from joint velocities."""
    J, T = arm.jacobian(q)
    R = T[:3, :3]
    x = J @ np.asarray(dq, float)
    return np.r_[R.T @ x[:3], R.T @ x[3:]]


class Link:
    """One pilot connection to the franka_ctl server: commands with replies, the 20 Hz state log, the deadman."""

    def __init__(self, base: str, robot: str):
        self.base, self.robot, self.rid, self.wait, self.log, self.state, self.holding = base, robot, 0, {}, [], {}, False
        sec = yaml.safe_load((ROOT / "config/secrets.yaml").read_text())
        self.http = requests.Session()
        self.http.verify = False
        r = self.http.post(base + "/api/login", json={"name": "blur-capture", "password": sec["gui_password"]}, timeout=5)
        r.raise_for_status()

    async def __aenter__(self):
        ctx = ssl.create_default_context()
        ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
        hdr = {"Cookie": "fc_session=" + self.http.cookies.get("fc_session")}
        url = self.base.replace("https", "wss") + "/ws"
        try:                                           # the header argument was renamed in websockets 14
            self.ws = await websockets.connect(url, ssl=ctx, max_size=None, additional_headers=hdr)
        except TypeError:
            self.ws = await websockets.connect(url, ssl=ctx, max_size=None, extra_headers=hdr)
        self.tasks = [asyncio.ensure_future(self._read()), asyncio.ensure_future(self._hold())]
        t0 = time.time()
        while not self.state and time.time() - t0 < 5:
            await asyncio.sleep(0.05)
        return self

    async def __aexit__(self, *a):
        for t in self.tasks:
            t.cancel()
        await self.ws.close()

    async def _read(self):
        async for raw in self.ws:
            m = json.loads(raw)
            if m.get("type") == "state":
                r = (m.get("robots") or {}).get(self.robot)
                if r:
                    self.state = dict(r, pilot=m.get("pilot"), you_pilot=m.get("you_pilot"))
                    if r.get("q") is not None:
                        self.log.append((time.time(), r["q"], r.get("dq"), r.get("s"), bool(r.get("moving"))))
                        del self.log[:-4000]
            elif m.get("rid") in self.wait:
                self.wait.pop(m["rid"]).set_result(m)

    async def _hold(self):
        while True:
            if self.holding:
                await self.ws.send(json.dumps({"op": "hold", "robot": self.robot}))
            await asyncio.sleep(0.1)

    async def op(self, op: str, timeout: float = 30, **args) -> dict:
        self.rid += 1
        fut = asyncio.get_event_loop().create_future()
        self.wait[self.rid] = fut
        await self.ws.send(json.dumps({"op": op, "rid": self.rid, "robot": self.robot, **args}))
        m = await asyncio.wait_for(fut, timeout)
        if not m.get("ok"):
            raise RuntimeError(f"{op}: {m.get('error')}")
        return m

    async def stop(self, why: str):
        self.holding = False
        try:
            await self.ws.send(json.dumps({"op": "stop", "robot": self.robot}))
        except Exception:  # noqa: BLE001
            pass
        print("STOP:", why)

    def cam(self) -> dict:
        return self.http.get(self.base + "/api/cinema/state", params={"robot": self.robot}, timeout=8).json()

    def cam_cmd(self, action: str, **args) -> None:
        r = self.http.post(self.base + "/api/cinema/cmd", json={"action": action, "args": args}, timeout=8).json()
        if not r.get("ok"):
            raise RuntimeError(f"camera {action}: {r.get('error')}")

    async def cam_idle(self, timeout: float = 60) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout:
            await asyncio.sleep(0.25)
            s = self.cam()
            c = s["camera"]
            if c["connected"] and c["busy"] is None and c["queue"] == 0:
                if c.get("error"):
                    raise RuntimeError(f"camera: {c['error']}")
                return s
        raise RuntimeError("camera did not become idle")

    async def cam_set(self, key: str, want: str) -> str:
        s = self.cam()["camera"]["settings"].get(key)
        if not s:
            raise RuntimeError(f"camera has no setting {key}")
        norm = lambda v: str(v).lower().replace("f/", "").replace(" ", "")  # noqa: E731
        hit = next((c for c in s["choices"] if norm(c) == norm(want)), None)
        if hit is None:
            raise RuntimeError(f"camera does not offer {key} = {want}")
        if s["value"] != hit:
            self.cam_cmd("set", key=key, value=hit)
            await self.cam_idle(90)
        return hit


async def move(L: Link, plan: dict, args, what: str, fire=None) -> dict:
    """Run one checked plan with the deadman held; `fire(s)` is called on every state sample while it runs."""
    sf = plan["safety"]
    if sf["blocked"] or sf["modified"]:
        raise RuntimeError(f"{what}: the collision filter would cut or bend this path ({sf['by']})")
    if sf["clearance_mm"] is not None and sf["clearance_mm"] < args.min_clear_mm:
        raise RuntimeError(f"{what}: only {sf['clearance_mm']} mm clear ({sf['nearest']}); limit {args.min_clear_mm} mm")
    if args.dry:
        return {"T": plan["T_nom"], "clear": sf["clearance_mm"]}
    n0 = len(L.log)
    L.holding = True
    try:
        await L.ws.send(json.dumps({"op": "hold", "robot": L.robot}))      # the deadman has no reply
        await asyncio.sleep(0.05)
        await L.op("execute", id=plan["id"])
        t0, started = time.time(), False
        while True:
            await asyncio.sleep(0.02)
            st = L.state
            if STOP_FILE.exists():
                raise RuntimeError("~/STOP_BLUR exists")
            if st.get("errors"):
                raise RuntimeError(f"robot errors: {st['errors']}")
            started = started or bool(st.get("moving"))
            if fire:
                fire(st.get("s") or 0.0)
            if started and not st.get("moving"):
                break
            if time.time() - t0 > plan["T_nom"] + 25:
                raise RuntimeError(f"{what}: did not finish")
    except BaseException as e:
        await L.stop(f"{what}: {e}")
        raise
    finally:
        L.holding = False
    await asyncio.sleep(0.25)
    return {"T": plan["T_nom"], "clear": sf["clearance_mm"], "log": L.log[n0:]}


async def goto(L: Link, q, args, what: str) -> None:
    if np.max(np.abs(np.array(L.state["q"]) - q)) < 2e-3:
        return
    await L.op("speed", value=0.10)                    # repositioning is slow; only the measured move runs at --plan-speed
    plan = (await L.op("plan", kind="joints", args={"q": [float(v) for v in q]}))["plan"]
    r = await move(L, plan, args, what)
    if args.dry:
        print(f"  ok   {what:22s} T {r['T']:.2f} s  clear {r['clear']} mm")
    if not args.dry and np.max(np.abs(np.array(L.state["q"]) - q)) > 0.02:
        raise RuntimeError(f"{what}: ended {np.max(np.abs(np.array(L.state['q']) - q)):.3f} rad from the target")


async def set_iso(L: Link, args, tau: float, f_number=None) -> str:
    """ISO for a correct exposure at shutter tau (and aperture f_number), from the ISO found at 1/30 s and --iso-aperture."""
    ch = [c for c in L.cam()["camera"]["settings"]["iso"]["choices"] if c.isdigit()]
    want = args.iso_at_30 * (1 / 30) / tau * ((f_number / args.iso_aperture) ** 2 if f_number else 1.0)
    return await L.cam_set("iso", min(ch, key=lambda c: abs(np.log(int(c) / want))))


async def burst(L: Link, arm: Arm, q_c, cam, args, out) -> int:
    """The "shoot in the dark" set: N short, noisy frames, each from a slightly different camera pose (hand-held-like
    jitter: about 0.3 deg and 2 mm, seeded), the arm at rest for every frame so each photo's pose is exact; then one
    clean frame at the centre (long shutter, low ISO). The frames can be merged by the robot's poses or by the image."""
    rng = np.random.default_rng(args.seed)
    T_c, poses = arm.fk(q_c), []
    for i in range(args.burst):
        xi = np.r_[rng.normal(0, 0.002, 3), rng.normal(0, np.deg2rad(0.3), 3)] if i else np.zeros(6)
        q, ok = arm.ik(T_c @ exp_se3(xi, 1.0), np.array(q_c, float), q_rest=q_c, margin=0.12)
        if not ok:
            raise RuntimeError(f"burst frame {i}: no IK solution")
        poses.append((xi, q))
    tau, n = eval(args.burst_shutter), 0
    if cam is not None and not args.dry:
        await L.cam_set("shutter", args.burst_shutter)
        if args.iso_at_30:
            await set_iso(L, args, tau)
    frames = []
    for i, (xi, q) in enumerate(poses):
        tag = f"burst_{i:02d}"
        await goto(L, q, args, tag)
        if args.dry or cam is None:
            continue
        await asyncio.sleep(0.8)                        # let the arm settle: the pose must be exact
        L.cam_cmd("capture", tag=tag)
        c = await L.cam_idle(60)
        shot = next((x for x in c["captures"] if x.get("tag") == tag), None)
        frames.append({"tag": tag, "xi": xi.tolist(), "q": [float(v) for v in L.state["q"]], "T_base_cam": arm.fk(np.array(L.state["q"], float)).tolist(),
                       "photo": shot and {"day": shot["day"], "files": shot["files"]}})
        n += 1
        print(f"  done {tag}  offset {1e3 * np.linalg.norm(xi[:3]):.1f} mm {np.rad2deg(np.linalg.norm(xi[3:])):.2f} deg  photo {shot and shot['files']}")
    await goto(L, q_c, args, "burst to centre")
    if cam is not None and not args.dry:
        await asyncio.sleep(1.0)
        await L.cam_set("shutter", args.clean_shutter)
        if args.iso_at_30:
            await set_iso(L, args, eval(args.clean_shutter))
        L.cam_cmd("capture", tag="burst_clean")
        c = await L.cam_idle(90)
        shot = next((x for x in c["captures"] if x.get("tag") == "burst_clean"), None)
        (out / "burst.json").write_text(json.dumps({"shutter": args.burst_shutter, "clean_shutter": args.clean_shutter, "frames": frames,
                                                    "clean": shot and {"day": shot["day"], "files": shot["files"]}}, indent=1))
    return n


async def run(args) -> int:
    arm = Arm()
    arm.F_T_EE = F_T_CAM
    T_move, span = args.move_s, args.move_s / PEAK
    names = list(twists()) if args.twists == "all" else args.twists.split(",")
    shutters = args.shutters.split(",")
    apertures = [a_.strip().lower().replace("f/", "") for a_ in args.apertures.split(",") if a_.strip()] or [""]
    out = ROOT / "captures" / "blur" / time.strftime("%Y%m%d_%H%M%S")
    hi = HiLog(args.robot, args.hi_addr)                # fast telemetry, read-only; empty when arm_node is not reachable
    async with Link(args.url, args.robot) as L:
        st = L.state
        if not st.get("online") or st.get("q") is None:
            print("robot is not online"); return 2
        q_c = np.array(st["q"], float)
        cam = None if args.no_camera else L.cam()
        if cam is not None and not cam["camera"]["connected"]:
            print("camera is not connected:", cam["camera"].get("note")); return 2
        if cam is not None and cam["tool"] != "cinema":
            print(f"{args.robot}'s end effector is set to {cam['tool']}, not the Sony camera"); return 2
        print(f"robot {args.robot}  q_c = {np.round(q_c, 3).tolist()}  pilot = {st.get('pilot')}")
        print(f"move {T_move:.1f} s, scale {args.speed_scale:g}: peak {np.rad2deg(W_PEAK) * args.speed_scale:.1f} deg/s, {1e3 * V_PEAK * args.speed_scale:.0f} mm/s")
        # every screw is solved and planned once up front: nothing moves until all of them pass
        paths = {}
        for name in names:
            xi = twists()[name] * args.speed_scale
            try:
                Q = screw_path(arm, q_c, xi, span)
                T0, T1 = arm.fk(Q[0]), arm.fk(Q[-1])
                paths[name] = (xi, Q)
                print(f"  {name:9s} travel {1e3 * np.linalg.norm(T1[:3, 3] - T0[:3, 3]):5.0f} mm, {np.rad2deg(np.linalg.norm(rot_err(T1[:3, :3], T0[:3, :3]))):4.1f} deg, "
                      f"joints {np.rad2deg(np.max(np.abs(Q - q_c))):4.1f} deg from centre")
            except RuntimeError as e:
                print(f"  {name:9s} SKIPPED: {e}")
        if not paths:
            return 2
        if not args.dry or args.claim:
            await L.op("claim", force=bool(args.force))
            await L.op("speed", value=args.plan_speed)
        if args.dry and not args.claim:
            print("dry run without the pilot seat: IK only (add --claim to also run the server's planner and collision check)")
            return 0
        if not args.dry:
            out.mkdir(parents=True, exist_ok=True)
            (out / "session.json").write_text(json.dumps({"robot": args.robot, "q_c": q_c.tolist(), "move_s": T_move, "speed_scale": args.speed_scale,
                                                          "F_T_CAM": F_T_CAM.tolist(), "args": vars(args), "t": time.time()}, indent=1))
        done = 0
        try:
            if args.burst:
                done = await burst(L, arm, q_c, cam, args, out)
                paths = {}
            for name, (xi, Q) in paths.items():
                for ap_, sh in [(a_, s_) for a_ in apertures for s_ in shutters]:
                    tau = eval(sh) if cam is not None else 0.0   # "1/30" -> seconds (values come from --shutters only)
                    if cam is not None and not args.dry:
                        if ap_:
                            await L.cam_set("aperture", ap_)
                        await L.cam_set("shutter", sh)
                        if args.iso_at_30:
                            await set_iso(L, args, tau, float(ap_) if ap_ else None)
                    for rep in range(args.reps):
                        tag = f"{name}_{('f' + ap_.replace('.', 'p') + '_') if ap_ else ''}{sh.replace('/', '-')}_r{rep}"
                        await goto(L, Q[0], args, f"{tag} to start")
                        # dry run: the arm is still at the centre, so the far half of the screw is what can be checked from here
                        wp = Q[len(Q) // 2 + 1:] if args.dry else Q[1:]
                        await L.op("speed", value=args.plan_speed)
                        plan = (await L.op("plan", kind="path", args={"q": wp.tolist(), "duration": T_move}))["plan"]
                        if plan["T_nom"] > T_move * 1.05:
                            raise RuntimeError(f"{tag}: the planner needs {plan['T_nom']:.2f} s (speed limit); raise --plan-speed or --move-s")
                        fired, seen = {}, []
                        lead = args.lead_s + tau / 2                # request this long before the middle of the move

                        def fire(s, fired=fired, seen=seen, tag=tag, lead=lead):
                            # Progress s runs 0..1 and the speed peaks at s = 0.5. The value still showing from the previous
                            # move is ignored (armed only once s has been seen below 0.2), and the request goes out when
                            # s, extrapolated by its measured rate over the lead time, reaches 0.5.
                            now = time.time()
                            if fired or not L.state.get("moving"):
                                return
                            if not seen and s > 0.2:
                                return
                            if not seen or s != seen[-1][1]:
                                seen.append((now, s))
                            old = next((x for x in reversed(seen) if now - x[0] >= 0.3), seen[0])
                            rate = (s - old[1]) / max(now - old[0], 1e-3) if now - old[0] > 0.15 else 0.0
                            if s > 0.1 and rate > 0 and s + rate * lead >= 0.5:
                                fired.update(t=now, s=s, rate=rate)
                                if cam is not None and not args.dry:
                                    L.cam_cmd("capture", tag=tag)
                        res = await move(L, plan, args, tag, fire)
                        if args.dry:
                            print(f"  ok   {tag:22s} T {res['T']:.2f} s  clear {res['clear']} mm")
                            continue
                        rec = {"tag": tag, "twist": name, "xi_cmd": xi.tolist(), "shutter": sh, "aperture": ap_ or None, "tau": tau, "rep": rep, "T_nom": plan["T_nom"],
                               "clear_mm": res["clear"], "s_fire": fired.get("s"), "s_rate": fired.get("rate"), "t_fire": fired.get("t"), "lead_s": args.lead_s,
                               "log": [{"t": t, "q": q, "dq": dq, "s": s, "moving": mv} for t, q, dq, s, mv in res["log"]],
                               "log_hi": hi.slice(res["log"][0][0] - 0.3, time.time()) if res["log"] else []}
                        pk = max((np.r_[np.linalg.norm(cam_twist(arm, r["q"], r["dq"])[:3]), np.linalg.norm(cam_twist(arm, r["q"], r["dq"])[3:])]
                                  for r in rec["log"] if r["dq"] is not None), key=lambda x: x[0] + x[1], default=np.zeros(2))
                        if cam is not None:
                            c = await L.cam_idle(60)
                            shot = next((x for x in c["captures"] if x.get("tag") == tag), None)
                            rec["photo"] = shot and {"day": shot["day"], "files": shot["files"]}
                        (out / f"{tag}.json").write_text(json.dumps(rec))
                        done += 1
                        print(f"  done {tag:22s} peak {1e3 * pk[0]:5.0f} mm/s {np.rad2deg(pk[1]):5.1f} deg/s  clear {res['clear']} mm  photo {rec.get('photo') and rec['photo']['files']}")
                if cam is not None and not args.dry and args.sharp:             # sharp reference at the centre pose, robot at rest
                    await goto(L, q_c, args, f"{name} to centre")
                    await asyncio.sleep(1.0)
                    L.cam_cmd("capture", tag=f"{name}_sharp")
                    await L.cam_idle(60)
            await goto(L, q_c, args, "back to centre")
        finally:
            await L.stop("run ended") if L.state.get("moving") else None
            if not args.dry or args.claim:
                try:
                    await L.op("speed", value=0.10)
                    await L.op("release")
                except Exception as e:  # noqa: BLE001
                    print("release:", e)
        print(f"{done} trials saved in {out}" if not args.dry else "dry run: nothing moved")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="https://127.0.0.1:8800")
    ap.add_argument("--robot", default="joe")
    ap.add_argument("--twists", default="all", help="all, or a comma list of: " + ", ".join(twists()))
    ap.add_argument("--shutters", default="1/250,1/125,1/60,1/30,1/15,1/8")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--speed-scale", type=float, default=1.0, help="fraction of 15 deg/s and 0.15 m/s")
    ap.add_argument("--move-s", type=float, default=2.0, help="duration of each move")
    ap.add_argument("--plan-speed", type=float, default=0.3, help="planner's joint speed limit (fraction of the FR3 limits)")
    ap.add_argument("--lead-s", type=float, default=0.35, help="shutter delay after the capture request (measure it: robot/blur_calib.py lag)")
    ap.add_argument("--hi-addr", default=None, help="tcp://host:port of arm_node's telemetry (default: config/robots.yaml)")
    ap.add_argument("--iso-at-30", type=int, default=0, help="ISO that exposes correctly at 1/30 s; scaled with the shutter. 0 = leave ISO alone")
    ap.add_argument("--min-clear-mm", type=float, default=50.0, help="refuse a move that comes closer than this to anything in the collision model")
    ap.add_argument("--apertures", default="", help='aperture ladder, e.g. "1.4,2.8,5.6,11,22" (every twist x shutter is repeated at each; default: leave the aperture alone)')
    ap.add_argument("--iso-aperture", type=float, default=8.0, help="the aperture --iso-at-30 was found at (cam_prep uses f/8)")
    ap.add_argument("--burst", type=int, default=0, help="instead of the twists: this many short frames from jittered poses, then a clean frame")
    ap.add_argument("--burst-shutter", default="1/250")
    ap.add_argument("--clean-shutter", default="1/4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-camera", action="store_true", help="motion only")
    ap.add_argument("--sharp", action="store_true", help="also take a sharp photo at the centre pose after each twist")
    ap.add_argument("--dry", action="store_true", help="solve and check everything, move nothing")
    ap.add_argument("--claim", action="store_true", help="with --dry: take the pilot seat so the server's planner checks every path")
    ap.add_argument("--force", action="store_true", help="take the pilot seat from whoever holds it")
    a = ap.parse_args()
    if STOP_FILE.exists():
        sys.exit("~/STOP_BLUR exists: remove it first")
    try:
        sys.exit(asyncio.get_event_loop().run_until_complete(run(a)))
    except (RuntimeError, asyncio.TimeoutError) as e:
        sys.exit(f"ABORTED: {e or type(e).__name__}")
