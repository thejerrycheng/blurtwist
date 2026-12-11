"""Show moves for the camera on the flange (BlurTwist designed-motion shots). Same safety path as blur_capture.py:
every plan goes through the server's planner and collision filter, the deadman is held only while a move runs, and a
plan closer than --min-clear-mm is refused.

    python robot/show_moves.py orbit --shape heart --dry --claim     # check only
    python robot/show_moves.py orbit --shape circle --radius-mm 18 --focus-m 0.4 --shutter 2
    python robot/show_moves.py ramp --twist pan --shutter 1/15

orbit  The robot draws the aperture. The lens centre traces a closed shape of the given radius in the lens plane while
       the lens axis keeps passing through a point --focus-m in front of the start pose. Stop the lens down (f/16-f/22)
       and focus at that distance: out-of-focus lights take the shape of the path. The path is traced twice and the
       exposure covers the middle lap (path fraction 0.25-0.75, where the speed stays near its peak), so the shape is
       drawn about evenly.
ramp   Coded motion. The same short screw path photographed twice with the same shutter and the same streak length
       (--blur-px at the working resolution): "start" exposes the first half of a move lasting 2 x shutter, so the
       camera accelerates from rest through the exposure (blur without the box's spectral zeros, weighted towards
       the start); "mid" exposes the middle half of a slower move (3.6 x shutter) at near-constant speed (box-like).
       A rest-to-rest move barely travels in its first instants, so this needs a long shutter (default 1/2 s).

Timing: the arm runs a plan slower than its nominal duration (about 1.25x on the real arm, 2x in simulation), so each
shot is preceded by rehearsal passes without a photo that measure when the window's path fractions are reached and
stretch the move until that takes one shutter time. --lead-s, the delay between the capture request and the shutter
opening, is still a guess until calibrated, so check the photos. Stop: Ctrl-C, the GUI's STOP, `touch ~/STOP_BLUR`, or the E-stop. Output: captures/show/<session>/.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blur_capture import ROOT, STOP_FILE, F_T_CAM, Arm, Link, cam_twist, goto, move, rot_err, screw_path, twists  # noqa: E402

MID, START = (0.25, 0.75), (0.004, 0.5)      # exposure windows as fractions of the path length


def shape_pts(name: str, n: int) -> np.ndarray:
    """Closed unit-size outline (max radius 1), n points, start = end."""
    a = np.linspace(0, 2 * np.pi, n)
    if name == "circle":
        return np.c_[np.cos(a), np.sin(a)]
    if name == "heart":
        x = 16 * np.sin(a) ** 3
        y = -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a))     # image y is down
        p = np.c_[x, y]; p -= p.mean(0)
        p /= np.max(np.linalg.norm(p, axis=1))
        ds = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]               # equal spacing along the outline
        return np.c_[np.interp(np.linspace(0, ds[-1], n), ds, p[:, 0]), np.interp(np.linspace(0, ds[-1], n), ds, p[:, 1])]
    raise SystemExit(f"unknown shape {name}")


def look_pose(T_c: np.ndarray, u: float, v: float, zf: float) -> np.ndarray:
    """Camera pose with the sensor centre moved by (u, v) in the start pose's image plane and the lens axis through the
    point zf in front of the start pose; no roll about the axis is added."""
    z = np.array([-u, -v, zf]); z /= np.linalg.norm(z)
    x = np.array([1.0, 0, 0]) - z[0] * z; x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, np.cross(z, x), z]
    T[:3, 3] = [u, v, 0]
    return T_c @ T


def orbit_path(arm: Arm, q_c, shape: str, radius: float, zf: float, n: int = 61) -> np.ndarray:
    """Joint waypoints: centre -> onto the outline, two laps, back to the centre is left to goto()."""
    T_c = arm.fk(q_c)
    P = shape_pts(shape, n) * radius
    uv = np.r_[np.linspace([0, 0], P[0], 6)[1:], P[1:], P[1:]]            # lead-in, lap, lap
    Q, q = [], np.array(q_c, float)
    for u, v in uv:
        q, ok = arm.ik(look_pose(T_c, u, v, zf), q, q_rest=q_c, margin=0.12)
        if not ok:
            raise RuntimeError("no IK solution on the orbit (reach or joint limit)")
        Q.append(q)
    Q = np.array(Q)
    if np.max(np.abs(np.diff(np.r_[[q_c], Q], axis=0))) > 0.1:
        raise RuntimeError("IK jumps along the orbit")
    return Q


def window_times(log, t0, win):
    """Times (from the start of the move) at which the logged joint path passes the two path fractions."""
    t = np.array([x[0] for x in log]) - t0
    q = np.array([x[1] for x in log])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 0]                      # strictly increasing for the interpolation
    return tuple(float(np.interp(f * d[-1], d[keep], t[keep])) for f in win)


async def timed_move(L: Link, plan: dict, args, tag: str, t_open: float, cam: bool):
    """Run the plan and request the photo so that the shutter opens t_open seconds after the arm starts moving
    (t_open < lead: the request goes out before the move starts)."""
    st = {"t0": None, "fired": None}
    pre = args.lead_s - t_open
    if cam and not args.dry and pre > 0:
        L.cam_cmd("capture", tag=tag); st["fired"] = time.time()
        await asyncio.sleep(max(0.0, pre - 0.12))                         # execute takes about 0.1 s to start the arm

    def fire(_s):
        now = time.time()
        if st["t0"] is None and L.state.get("moving"):
            st["t0"] = now
        if st["fired"] is None and st["t0"] is not None and now - st["t0"] >= t_open - args.lead_s:
            st["fired"] = now
            if cam and not args.dry:
                L.cam_cmd("capture", tag=tag)
    res = await move(L, plan, args, tag, fire)
    return res, st


async def run(args) -> int:
    arm = Arm(); arm.F_T_EE = F_T_CAM
    tau = float(eval(args.shutter))                                       # "1/15" or "2" -> seconds (from --shutter only)
    out = ROOT / "captures" / "show" / time.strftime("%Y%m%d_%H%M%S")
    async with Link(args.url, args.robot) as L:
        st = L.state
        if not st.get("online") or st.get("q") is None:
            print("robot is not online"); return 2
        q_c = np.array(st["q"], float)
        cam = not args.no_camera
        if cam:
            c = L.cam()
            if not c["camera"]["connected"]:
                print("camera is not connected:", c["camera"].get("note")); return 2
        if args.cmd == "orbit":
            T_move = tau / 0.28
            Q = orbit_path(arm, q_c, args.shape, args.radius_mm / 1e3, args.focus_m)
            jobs = [(f"orbit_{args.shape}", Q, T_move, MID)]
            print(f"orbit {args.shape}: radius {args.radius_mm:g} mm about a point {args.focus_m:g} m ahead, exposure {tau:g} s over the middle lap; "
                  f"joints {np.rad2deg(np.max(np.abs(Q - q_c))):.1f} deg from centre; f/{args.f_number:g} looks like f/{args.focal_mm / (2 * args.radius_mm):.1f} at {args.focal_mm:g} mm")
        else:
            xi = twists()[args.twist]
            f_px = args.focal_mm / 35.9 * args.work_px                      # focal length in pixels at the working width
            px_per_s = {"pan": f_px * np.linalg.norm(xi[3:]), "tilt": f_px * np.linalg.norm(xi[3:]), "roll": 0.3 * args.work_px * np.linalg.norm(xi[3:]),
                        "truck": f_px * np.linalg.norm(xi[:3]) / args.depth_m, "pedestal": f_px * np.linalg.norm(xi[:3]) / args.depth_m,
                        "dolly": 0.3 * args.work_px * np.linalg.norm(xi[:3]) / args.depth_m}[args.twist]   # roll, dolly: at 0.3 of the width from the centre
            span = 2 * args.blur_px / px_per_s                              # seconds of the unit twist: the exposure sees half the path
            Q = screw_path(arm, q_c, xi, span, n=15)
            jobs = [(f"ramp_{args.twist}_mid", Q, tau / 0.28, MID), (f"ramp_{args.twist}_start", Q, 2 * tau, START)]
            T0, T1 = arm.fk(Q[0]), arm.fk(Q[-1])
            print(f"ramp {args.twist}: path {1e3 * np.linalg.norm(T1[:3, 3] - T0[:3, 3]):.1f} mm, {np.rad2deg(np.linalg.norm(rot_err(T1[:3, :3], T0[:3, :3]))):.2f} deg; "
                  f"streak {args.blur_px:g} px at {args.work_px} px width; exposure {tau:g} s")
        if not args.dry or args.claim:
            await L.op("claim", force=bool(args.force))
        if args.dry and not args.claim:
            print("dry run without the pilot seat: IK only (add --claim for the server's planner and collision check)"); return 0
        if not args.dry:
            out.mkdir(parents=True, exist_ok=True)
            (out / "session.json").write_text(json.dumps({"robot": args.robot, "q_c": q_c.tolist(), "F_T_CAM": F_T_CAM.tolist(), "args": vars(args), "t": time.time()}, indent=1))
            if cam:
                await L.cam_set("shutter", args.shutter if tau < 0.4 else next(
                    (ch for ch in L.cam()["camera"]["settings"]["shutter"]["choices"] if ch.rstrip('"s').replace(" ", "") in (f"{tau:g}", f"{tau:.1f}")), args.shutter))
        try:
            for tag, Qj, T, win in jobs:
                start = q_c if args.cmd == "orbit" else Qj[0]
                wp = Qj if args.cmd == "orbit" else (Qj[len(Qj) // 2 + 1:] if args.dry else Qj[1:])

                async def one(T, t_open, shoot):
                    await goto(L, start, args, f"{tag} to start")
                    await asyncio.sleep(0.5)
                    await L.op("speed", value=args.plan_speed)
                    plan = (await L.op("plan", kind="path", args={"q": np.asarray(wp).tolist(), "duration": T}))["plan"]
                    res, tm = await timed_move(L, plan, args, tag, t_open if shoot else 1e9, cam and shoot)
                    return plan, res, tm

                if args.dry:
                    plan, res, _ = await one(T, 0.0, False)
                    print(f"  ok   {tag:22s} T {res['T']:.2f} s  clear {res['clear']} mm"); continue
                # The arm runs a plan slower than its nominal time, so the window is timed on rehearsal passes: measure when
                # the path fractions are reached, stretch the move until that takes one shutter time, then shoot.
                for k in range(args.rehearsals):
                    plan, res, tm = await one(T, 0.0, False)
                    ta, tb = window_times(res["log"], tm["t0"], win)
                    print(f"  rehearsal {k + 1}: nominal {plan['T_nom']:.2f} s; path {win[0]:g}-{win[1]:g} reached at {ta:.2f}-{tb:.2f} s ({tb - ta:.2f} s; want {tau:g} s)")
                    if abs((tb - ta) / tau - 1) < 0.08 and k > 0:
                        break
                    ta, T = ta * tau / (tb - ta), T * tau / (tb - ta)      # the timeline stretches with the move
                plan, res, tm = await one(T, ta, True)
                ta2, tb2 = window_times(res["log"], tm["t0"], win)
                rec = {"tag": tag, "shutter": args.shutter, "tau": tau, "T_nom": plan["T_nom"], "window": list(win), "t_open_planned": ta, "window_measured": [ta2, tb2],
                       "t_move_start": tm["t0"], "t_request": tm["fired"], "lead_s": args.lead_s, "clear_mm": res["clear"],
                       "log": [{"t": t, "q": q, "dq": dq, "s": s, "moving": mv} for t, q, dq, s, mv in res["log"]]}
                if cam:
                    c = await L.cam_idle(60 + 2 * tau)
                    shot = next((x for x in c["captures"] if x.get("tag") == tag), None)
                    rec["photo"] = shot and {"day": shot["day"], "files": shot["files"]}
                (out / f"{tag}.json").write_text(json.dumps(rec))
                print(f"  done {tag:22s} window {ta2:.2f}-{tb2:.2f} s ({tb2 - ta2:.2f} s vs shutter {tau:g} s)  clear {res['clear']} mm  photo {rec.get('photo') and rec['photo']['files']}")
            await goto(L, q_c, args, "back to centre")
        finally:
            await L.stop("run ended") if L.state.get("moving") else None
            if not args.dry or args.claim:
                try:
                    await L.op("speed", value=0.10); await L.op("release")
                except Exception as e:  # noqa: BLE001
                    print("release:", e)
        print(f"saved in {out}" if not args.dry else "dry run: nothing moved")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["orbit", "ramp"])
    ap.add_argument("--url", default="https://127.0.0.1:8800")
    ap.add_argument("--robot", default="joe")
    ap.add_argument("--shutter", default=None, help='exposure in seconds, e.g. "2" or "1/2" (default: 2 for orbit, 1/2 for ramp)')
    ap.add_argument("--shape", default="circle", choices=["circle", "heart"])
    ap.add_argument("--radius-mm", type=float, default=18.0)
    ap.add_argument("--focus-m", type=float, default=0.4, help="distance from the sensor to the pivot (focus) point")
    ap.add_argument("--focal-mm", type=float, default=35.0)
    ap.add_argument("--f-number", type=float, default=22.0)
    ap.add_argument("--twist", default="pan", choices=["pan", "tilt", "roll", "truck", "pedestal", "dolly"])
    ap.add_argument("--blur-px", type=float, default=20.0, help="ramp: streak length at the working resolution")
    ap.add_argument("--work-px", type=int, default=1280, help="image width the analysis runs at")
    ap.add_argument("--depth-m", type=float, default=0.55, help="ramp: scene distance (for translations)")
    ap.add_argument("--plan-speed", type=float, default=0.3)
    ap.add_argument("--lead-s", type=float, default=0.35)
    ap.add_argument("--rehearsals", type=int, default=3, help="timing passes without a photo before each shot")
    ap.add_argument("--min-clear-mm", type=float, default=50.0)
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--claim", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.shutter = a.shutter or ('2' if a.cmd == 'orbit' else '1/2')
    if STOP_FILE.exists():
        sys.exit("~/STOP_BLUR exists: remove it first")
    try:
        sys.exit(asyncio.get_event_loop().run_until_complete(run(a)))
    except (RuntimeError, asyncio.TimeoutError) as e:
        sys.exit(f"ABORTED: {e or type(e).__name__}")
