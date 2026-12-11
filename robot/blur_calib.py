"""Calibration for the blur experiments, from photos of the scene itself (no target needed, any textured flat scene).
Same safety path as blur_capture.py (server planner, collision filter, deadman, --min-clear-mm).

    python robot/blur_calib.py static --dry --claim      # check the poses only
    python robot/blur_calib.py static        # 5 sharp photos at rest: centre, pan +-3 deg, truck +-20 mm
    python robot/blur_calib.py lag           # static first if not done, then 5 pans photographed at 1/250 s

static  Image shift (phase correlation, 1280 px working width) between the centre photo and the offset photos gives
          px_per_rad   how far the picture moves per radian of pan, and in which direction (ideal: along +-x only;
                       the angle off x is the roll error of the camera model on the flange);
          z_m          distance to the scene plane, from the truck baseline: Z = f_px * b / shift, f_px from the lens's
                       reported focal length and a 35.9 mm sensor width;
          pupil_z_m    how far in front of the modelled camera origin the lens's entrance pupil sits, from the extra
                       shift a pan produces over pure rotation: px_per_rad = f_px (1 + r / Z). Relies on z_m and f_px.
lag     The arm pans through the centre pose at full speed; a capture is requested when the path fraction passes
        --s-req, with a 1/250 s shutter so the photo is nearly sharp. The photo's shift against the centre photo says
        which pan angle the camera was at when the shutter opened; the robot log says when it was at that angle.
        lead_s = that time minus the request time. Median over the passes is written to captures/blur/calib.json,
        which tools/blur_day.sh passes to the capture scripts as --lead-s.

Not validated on the real arm or camera yet (the simulated camera has no scene); the image-shift maths is checked by
`blur_calib.py selftest` on synthetic shifts.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blur_capture import ROOT, F_T_CAM, W_PEAK, PEAK, Arm, Link, exp_se3, goto, move, screw_path, twists  # noqa: E402
from state_log import HiLog, best_log  # noqa: E402

WW, SENSOR_MM = 1280, 35.9
CAL = ROOT / "captures/blur/calib.json"


def gray(path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise RuntimeError(f"cannot read {path}")
    return cv2.resize(im, (WW, round(im.shape[0] * WW / im.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float32)


def shift_px(a: np.ndarray, b: np.ndarray):
    """Shift (dx, dy) of picture b's content relative to picture a's, in working pixels, and the correlation peak
    (about 1 for a clean match; below about 0.05 the answer is not to be trusted)."""
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 25)                   # noqa: E731 - drop the lighting gradient
    (dx, dy), resp = cv2.phaseCorrelate(hp(a), hp(b), win)
    return np.array([dx, dy]), float(resp)


def pan_angle(arm: Arm, q_c, q) -> float:
    """Rotation of the camera about its own y axis relative to the centre pose (rad)."""
    R = arm.fk(q_c)[:3, :3].T @ arm.fk(np.asarray(q, float))[:3, :3]
    return float(np.arctan2(R[0, 2], R[2, 2]))


def load_cal() -> dict:
    return json.loads(CAL.read_text()) if CAL.exists() else {}


def save_cal(**kw) -> dict:
    c = dict(load_cal(), **kw, t=time.time())
    CAL.parent.mkdir(parents=True, exist_ok=True)
    CAL.write_text(json.dumps(c, indent=1))
    return c


async def photo(L: Link, tag: str) -> dict:
    await asyncio.sleep(1.0)                                              # let the arm settle
    L.cam_cmd("capture", tag=tag)
    return await fetch(L, tag)


async def fetch(L: Link, tag: str) -> dict:
    c = await L.cam_idle(60)
    shot = next((x for x in c["captures"] if x.get("tag") == tag), None)
    if not shot or not shot.get("jpg"):
        raise RuntimeError(f"no JPEG came back for {tag} (set the camera to RAW+JPEG or JPEG)")
    day = ROOT / "captures" / shot["day"]
    meta = json.loads((day / (Path(shot["jpg"]).stem + ".json")).read_text())
    return {"jpg": str(day / shot["jpg"]), "t_trigger": meta.get("t_trigger"), "focal_mm": meta.get("focal_mm"), "settings": meta.get("settings")}


async def set_exposure(L: Link, shutter: str) -> None:
    await L.cam_set("shutter", shutter)
    try:
        iso30 = json.loads((ROOT / "captures/blur/prep.json").read_text())["iso_at_30"]
    except Exception:  # noqa: BLE001 - no prep run: leave the ISO alone
        return
    ch = [c for c in L.cam()["camera"]["settings"]["iso"]["choices"] if c.isdigit()]
    want = iso30 * (1 / 30) / eval(shutter)
    await L.cam_set("iso", min(ch, key=lambda c: abs(np.log(int(c) / want))))


async def static(L: Link, arm: Arm, q_c, a) -> dict:
    e = np.eye(6)
    poses = {"centre": q_c}
    for name, xi, amt in [("pan+", e[4], a.pan_deg), ("pan-", e[4], -a.pan_deg), ("truck+", e[0], a.truck_mm), ("truck-", e[0], -a.truck_mm)]:
        s = np.deg2rad(amt) if name.startswith("pan") else 1e-3 * amt
        q, ok = arm.ik(arm.fk(q_c) @ exp_se3(xi, s), q_c, q_rest=q_c, margin=0.12)
        if not ok:
            raise RuntimeError(f"no IK solution for {name}")
        poses[name] = q
    if not a.dry:
        await set_exposure(L, "1/60")
    shots = {}
    for name, q in poses.items():
        await goto(L, q, a, f"calib {name}")
        if not a.dry:
            shots[name] = await photo(L, f"calib_{name.replace('+', 'p').replace('-', 'm')}")
    await goto(L, q_c, a, "back to centre")
    if a.dry:
        return {}
    g0 = gray(shots["centre"]["jpg"])
    d = {k: shift_px(g0, gray(v["jpg"])) for k, v in shots.items() if k != "centre"}
    resp = min(v[1] for v in d.values())
    g_pan = (d["pan+"][0] - d["pan-"][0]) / (2 * np.deg2rad(a.pan_deg))                   # px per rad, a vector
    g_tr = (d["truck+"][0] - d["truck-"][0]) / (2e-3 * a.truck_mm)                        # px per m
    f_mm = shots["centre"]["focal_mm"] or L.cam()["camera"].get("focal_mm")
    if not f_mm:
        raise RuntimeError("the camera did not report its focal length; pass --focal-mm")
    f_px = float(a.focal_mm or f_mm) / SENSOR_MM * WW
    z = f_px / np.linalg.norm(g_tr)
    r = z * (np.linalg.norm(g_pan) / f_px - 1)
    c = save_cal(px_per_rad=g_pan.tolist(), px_per_m=g_tr.tolist(), f_px=f_px, focal_mm=float(a.focal_mm or f_mm), z_m=float(z), pupil_z_m=float(r),
                 pan_dir_deg=float(np.rad2deg(np.arctan2(g_pan[1], g_pan[0]))), truck_dir_deg=float(np.rad2deg(np.arctan2(g_tr[1], g_tr[0]))),
                 min_response=resp, centre_jpg=shots["centre"]["jpg"], q_c=np.asarray(q_c).tolist(), working_width=WW,
                 static={k: {"shift_px": v[0].tolist(), "response": v[1], "jpg": shots[k]["jpg"]} for k, v in d.items()})
    print(f"pan:   {np.linalg.norm(g_pan) * np.pi / 180:.2f} px/deg along {c['pan_dir_deg']:+.1f} deg  (pure rotation would give {f_px * np.pi / 180:.2f} px/deg)")
    print(f"truck: {np.linalg.norm(g_tr) / 1e3:.3f} px/mm along {c['truck_dir_deg']:+.1f} deg  ->  scene plane at Z = {z:.3f} m (lens {c['focal_mm']:g} mm, f = {f_px:.0f} px)")
    print(f"entrance pupil {1e3 * r:+.0f} mm in front of the modelled camera origin (from the two lines above)")
    print(f"weakest correlation peak {resp:.3f}" + ("  <- LOW: is the scene textured, in focus and unchanged between photos?" if resp < 0.05 else ""))
    return c


async def lag(L: Link, arm: Arm, q_c, a, hi: HiLog) -> None:
    c = load_cal()
    if not c.get("px_per_rad") or np.max(np.abs(np.array(c.get("q_c", q_c)) - q_c)) > 2e-3:
        print("static calibration first (none saved for this centre pose)")
        c = await static(L, arm, q_c, a)
        if a.dry:
            c = {"px_per_rad": [1.0, 0.0]}
    g = np.array(c["px_per_rad"])
    Q = screw_path(arm, q_c, twists()["pan"], a.move_s / PEAK)
    if not a.dry:
        g0 = gray(c["centre_jpg"])
        await set_exposure(L, "1/250")
    out = []
    for i in range(a.reps):
        tag = f"lag_r{i}"
        await goto(L, Q[0], a, f"{tag} to start")
        await L.op("speed", value=a.plan_speed)
        wp = Q[len(Q) // 2 + 1:] if a.dry else Q[1:]
        plan = (await L.op("plan", kind="path", args={"q": wp.tolist(), "duration": a.move_s}))["plan"]
        fired = {}

        def fire(s, fired=fired, tag=tag):
            if fired or not L.state.get("moving") or not (a.s_req <= s < 0.9):
                return
            fired["t"] = time.time()
            if not a.dry:
                L.cam_cmd("capture", tag=tag)
            fired["t_ack"] = time.time()
        res = await move(L, plan, a, tag, fire)
        if a.dry:
            print(f"  ok   {tag:14s} T {res['T']:.2f} s  clear {res['clear']} mm")
            continue
        if not fired:
            print(f"  {tag}: path fraction never reached {a.s_req}; no photo"); continue
        ph = await fetch(L, tag)
        d, resp = shift_px(g0, gray(ph["jpg"]))
        th_img = float(d @ g / (g @ g))                                              # rad, on the calibrated px-per-rad line
        rows = best_log({"log": [{"t": t, "q": q} for t, q, *_ in res["log"]], "log_hi": hi.slice(res["log"][0][0] - 0.3, time.time())})
        t = np.array([r["t"] for r in rows]); th = np.array([pan_angle(arm, q_c, r["q"]) for r in rows])
        mv = np.abs(np.gradient(th, t)) > 0.05 * W_PEAK                              # the monotone part of the pan
        if mv.sum() < 3 or not (min(th[mv]) <= th_img <= max(th[mv])):
            print(f"  {tag}: photo angle {np.rad2deg(th_img):+.2f} deg is outside the logged pan ({np.rad2deg(th.min()):+.1f}..{np.rad2deg(th.max()):+.1f}); skipped"); continue
        o = np.argsort(th[mv])
        t_sh = float(np.interp(th_img, th[mv][o], t[mv][o]))
        rec = {"tag": tag, "lead_s": t_sh - fired["t"], "post_s": fired["t_ack"] - fired["t"], "server_trigger_s": (ph["t_trigger"] or np.nan) - fired["t"],
               "theta_deg": float(np.rad2deg(th_img)), "response": resp, "off_line_px": float(np.linalg.norm(d - th_img * g)), "n_log": len(rows),
               "log_hz": float((len(t) - 1) / (t[-1] - t[0])), "jpg": ph["jpg"]}
        out.append(rec)
        print(f"  {tag}: shutter {1e3 * rec['lead_s']:6.0f} ms after the request (server sent the trigger at {1e3 * rec['server_trigger_s']:.0f} ms), "
              f"camera at {rec['theta_deg']:+.2f} deg, peak {resp:.3f}, log {rec['log_hz']:.0f} Hz")
    await goto(L, q_c, a, "back to centre")
    good = [r["lead_s"] for r in out if r["response"] >= 0.05]
    if good:
        q1, med, q3 = np.percentile(good, [25, 50, 75])
        save_cal(lead_s=float(med), lead_iqr_s=[float(q1), float(q3)], lead_n=len(good), lag_runs=out)
        print(f"lead_s = {med:.3f} s (IQR {q1:.3f}-{q3:.3f}, n = {len(good)}) saved in {CAL}")
    elif not a.dry:
        print("no usable pass; nothing saved")


async def run(a) -> int:
    arm = Arm()
    arm.F_T_EE = F_T_CAM
    hi = HiLog(a.robot, a.hi_addr)
    async with Link(a.url, a.robot) as L:
        st = L.state
        if not st.get("online") or st.get("q") is None:
            print("robot is not online"); return 2
        q_c = np.array(st["q"], float)
        if not a.dry:
            cam = L.cam()
            if not cam["camera"]["connected"] or cam["tool"] != "cinema":
                print("camera not connected, or the end effector is not set to the Sony camera"); return 2
        if not a.dry or a.claim:
            await L.op("claim", force=bool(a.force))
            await L.op("speed", value=a.plan_speed)
        elif a.dry:
            print("dry run without the pilot seat: nothing to check (add --claim)"); return 0
        try:
            await (static(L, arm, q_c, a) if a.cmd == "static" else lag(L, arm, q_c, a, hi))
        finally:
            await L.stop("run ended") if L.state.get("moving") else None
            try:
                await L.op("speed", value=0.10)
                await L.op("release")
            except Exception as e:  # noqa: BLE001
                print("release:", e)
    return 0


def selftest() -> int:
    """Image-shift maths on synthetic data: a textured picture shifted by known amounts, and the angle-to-time lookup."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.random((1100, 1700)).astype(np.float32), (0, 0), 2.0) * 255
    crop = lambda dx, dy: cv2.warpAffine(base, np.float32([[1, 0, 210 + dx], [0, 1, 123 + dy]]), (WW, 854), flags=cv2.INTER_LINEAR)  # noqa: E731
    a0, worst = crop(0, 0), 0.0
    for dx, dy in [(3.4, -1.2), (-65.3, 0.0), (175.25, 2.5), (-0.3, 40.6)]:
        d, resp = shift_px(a0, crop(dx, dy) + rng.normal(0, 2, a0.shape).astype(np.float32))
        worst = max(worst, float(np.linalg.norm(d - [dx, dy])))
        print(f"  true ({dx:+7.2f}, {dy:+6.2f}) px  measured ({d[0]:+7.2f}, {d[1]:+6.2f})  peak {resp:.2f}")
    T, w, f, lead = 2.0, W_PEAK, 35 / SENSOR_MM * WW, 0.137                          # min-jerk pan, shutter 137 ms after the request
    th = lambda t: w * T / PEAK * (10 * (t / T) ** 3 - 15 * (t / T) ** 4 + 6 * (t / T) ** 5 - 0.5)      # noqa: E731
    tl = np.arange(0, T, 0.12)                                                       # an 8 Hz log
    t_req, g = 0.71, np.array([f * 1.05, 4.0])
    d, _ = shift_px(a0, crop(*(g * th(t_req + lead))))
    th_img = d @ g / (g @ g)
    est = np.interp(th_img, th(tl), tl) - t_req
    print(f"  lag: true {1e3 * lead:.0f} ms, recovered {1e3 * est:.1f} ms from an 8 Hz log")
    ok = worst < 0.3 and abs(est - lead) < 0.005
    print("selftest", "PASSED" if ok else "FAILED", f"(worst shift error {worst:.2f} px)")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["static", "lag", "selftest"])
    ap.add_argument("--url", default="https://127.0.0.1:8800")
    ap.add_argument("--robot", default="joe")
    ap.add_argument("--pan-deg", type=float, default=3.0)
    ap.add_argument("--truck-mm", type=float, default=20.0)
    ap.add_argument("--focal-mm", type=float, default=0.0, help="override the focal length the lens reports")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--s-req", type=float, default=0.3, help="path fraction at which the capture is requested")
    ap.add_argument("--move-s", type=float, default=2.0)
    ap.add_argument("--plan-speed", type=float, default=0.3)
    ap.add_argument("--min-clear-mm", type=float, default=50.0)
    ap.add_argument("--hi-addr", default=None)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--claim", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sys.exit(selftest() if a.cmd == "selftest" else asyncio.run(run(a)))


if __name__ == "__main__":
    main()
