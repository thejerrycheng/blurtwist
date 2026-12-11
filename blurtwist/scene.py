"""Simulated scene and rig for the BlurTwist study: a Franka FR3 (MuJoCo Menagerie model) carrying an a7R-style camera
+ 50 mm lens on its flange, looking across a chess set at a wall of fairy lights (bokeh sources).

build() returns (model, data, info). The arm is posed by IK so that the lens looks along a fixed cinematic axis; a
separate world camera "lens" sits at the lens' entrance pupil with explicit intrinsics, so off-axis aperture views are
exact pinhole renders (principal-point shift, no image resampling). Geom groups: 0 set, 1 camera rig, 2 robot visual
(menagerie), 4 aperture-sample markers, 5 fence occluder (not rendered in the experiments).
"""
import numpy as np
import mujoco
from scipy.optimize import least_squares

from blurtwist import config
from blurtwist import twist as T

FR3 = config.FR3_XML
W, H = T.SIM_W, T.SIM_H             # 2.39:1 letterbox
FOVY = T.SIM_FOVY                   # deg, ~ a 50 mm lens on a cinema crop
LENS = np.array([0.62, 0.0, 0.56])  # entrance pupil (world, m)
TILT = np.deg2rad(5.0)              # look slightly down onto the board
D = np.array([np.cos(TILT), 0, -np.sin(TILT)])   # optical axis
UPV = np.array([np.sin(TILT), 0, np.cos(TILT)])  # image up
RIGHT = np.cross(D, UPV)
F_PX = (H / 2) / np.tan(np.deg2rad(FOVY) / 2)
SENSOR_W = 0.036
F_LEN = F_PX * SENSOR_W / W
BOARD_X, TABLE_Z, SQ = 1.25, 0.40, 0.05


def _mat(spec, name, rgba, spec_=0.5, shin=0.5, refl=0.0, emis=0.0, tex=None, texrep=None):
    m = spec.add_material(name=name, rgba=rgba, specular=spec_, shininess=shin, reflectance=refl, emission=emis)
    if tex:
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex
        m.texrepeat = texrep
    return m


def _geom(body, **kw):
    g = body.add_geom()
    for k, v in kw.items():
        setattr(g, k, v)
    return g


def _piece(wb, kind, x, y, mat):
    z0 = TABLE_Z + 0.012
    C, S, B, CAP = (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE,
                    mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE)
    g = lambda t, sz, dz, dx=0.0: _geom(wb, type=t, size=sz, pos=[x + dx, y, z0 + dz], material=mat)
    g(C, [0.019, 0.005, 0], 0.005); g(C, [0.015, 0.004, 0], 0.013)          # base
    if kind == "pawn":
        g(CAP, [0.007, 0.012, 0], 0.03); g(S, [0.012, 0, 0], 0.052)
    elif kind == "rook":
        g(C, [0.011, 0.022, 0], 0.038); g(C, [0.015, 0.008, 0], 0.066)
    elif kind == "bishop":
        g(CAP, [0.008, 0.022, 0], 0.04); g(S, [0.011, 0, 0], 0.075); g(S, [0.004, 0, 0], 0.09)
    elif kind in ("king", "queen"):
        g(CAP, [0.009, 0.03, 0], 0.048); g(C, [0.014, 0.004, 0], 0.085); g(S, [0.012, 0, 0], 0.098)
        if kind == "king":
            g(B, [0.003, 0.003, 0.012], 0.122); g(B, [0.003, 0.009, 0.003], 0.124)
        else:
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                _geom(wb, type=S, size=[0.004, 0, 0], material=mat,
                      pos=[x + 0.012 * np.cos(a), y + 0.012 * np.sin(a), z0 + 0.108])


def build(markers=None, studio=False):
    spec = mujoco.MjSpec.from_file(str(FR3))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 2560, 1440
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 8
    spec.visual.headlight.ambient = [0.03, 0.03, 0.035]
    spec.visual.headlight.diffuse = [0.06, 0.06, 0.07]
    spec.visual.headlight.specular = [0, 0, 0]
    wb = spec.worldbody

    spec.add_texture(name="board", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.72, 0.64, 0.5], rgb2=[0.16, 0.1, 0.07], width=512, height=512)
    _mat(spec, "board", [1, 1, 1, 1], 0.4, 0.6, 0.08, tex="board", texrep=[4, 4])
    _mat(spec, "ivory", [0.93, 0.88, 0.78, 1], 0.6, 0.7, 0.05)
    _mat(spec, "ebony", [0.04, 0.04, 0.05, 1], 1.0, 1.0, 0.25)
    _mat(spec, "walnut", [0.18, 0.1, 0.06, 1], 0.3, 0.4)
    _mat(spec, "vl_black", [0.02, 0.02, 0.02, 1], 0.2, 0.2)
    _mat(spec, "vl_floor", [0.05, 0.05, 0.055, 1], 0.2, 0.3, 0.1)
    _mat(spec, "vl_wall", [0.03, 0.03, 0.035, 1], 0.0, 0.0)
    _mat(spec, "bodyblk", [0.2, 0.2, 0.21, 1], 0.9, 0.8)
    _mat(spec, "glass", [0.05, 0.08, 0.12, 1], 1.0, 1.0, 0.3)
    _mat(spec, "orange", [0.9, 0.35, 0.05, 1], 0.4, 0.4)
    _mat(spec, "alu", [0.62, 0.6, 0.57, 1], 0.9, 0.8, 0.1)
    _mat(spec, "marker", [1.0, 0.62, 0.15, 0.9], 0, 0, 0, emis=1.0)
    for i, c in enumerate([[1.0, 0.72, 0.38], [1.0, 0.8, 0.5], [1.0, 0.62, 0.3], [0.65, 0.8, 1.0]]):
        _mat(spec, f"bulb{i}", c + [1], 0, 0, 0, emis=1.0)

    P, Bx, C, S = mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE
    _geom(wb, type=P, size=[6, 6, 0.1], material="vl_floor")
    _geom(wb, type=Bx, size=[0.05, 3, 1.5], pos=[3.25, 0, 1.5], material="vl_wall")
    _geom(wb, type=Bx, size=[0.42, 0.6, 0.02], pos=[BOARD_X + 0.05, 0, TABLE_Z - 0.03], material="walnut")
    for sx in (-1, 1):
        for sy in (-1, 1):
            _geom(wb, type=Bx, size=[0.02, 0.02, (TABLE_Z - 0.05) / 2],
                  pos=[BOARD_X + 0.05 + sx * 0.38, sy * 0.55, (TABLE_Z - 0.05) / 2], material="walnut")
    _geom(wb, type=Bx, size=[4 * SQ, 4 * SQ, 0.006], pos=[BOARD_X, 0, TABLE_Z + 0.001], material="board")

    # a game in progress, pieces staggered in depth (rack-focus targets)
    sqx = lambda r: BOARD_X - 3.5 * SQ + r * SQ   # rank 0 = nearest the camera
    sqy = lambda f: -3.5 * SQ + f * SQ
    for kind, r, f, mt in [("pawn", 0, 3, "ivory"), ("pawn", 1, 5, "ivory"), ("bishop", 1, 2, "ivory"),
                           ("king", 3, 4, "ivory"), ("queen", 5, 3, "ebony"), ("rook", 6, 1, "ebony"),
                           ("pawn", 5, 6, "ebony"), ("king", 7, 5, "ebony"), ("knightless", 0, 0, None)]:
        if mt:
            _piece(wb, kind, sqx(r), sqy(f), mt)

    # fairy-light strings on the back wall (bokeh sources)
    rng = np.random.default_rng(3)
    for row, (zc, sag) in enumerate([(1.05, 0.22), (0.86, 0.18), (0.70, 0.14)]):
        ys = np.linspace(-1.6, 1.6, 34) + rng.normal(0, 0.02, 34)
        for y in ys:
            z = zc - sag * (1 - (y / 1.6) ** 2) + rng.normal(0, 0.01)
            _geom(wb, type=S, size=[0.009, 0, 0], pos=[3.15 - rng.uniform(0, 0.5), y, z],
                  material=f"bulb{rng.choice(4, p=[0.35, 0.3, 0.25, 0.1])}", contype=0, conaffinity=0)

    # see-through occluder: a fence between camera and board (group 5)
    for y in np.arange(-0.35, 0.36, 0.028):
        _geom(wb, type=C, size=[0.0035, 0.16, 0], pos=[0.86, y, TABLE_Z + 0.12], material="alu", group=5,
              contype=0, conaffinity=0)

    # lights: warm key, cool rim, faint fill
    for pos, aim, dif, cut in [([0.95, 0.75, 1.25], [BOARD_X, 0, TABLE_Z], [1.0, 0.85, 0.7], 28),
                               ([1.9, -0.6, 0.9], [BOARD_X, 0, TABLE_Z + 0.06], [0.45, 0.55, 0.8], 25),
                               ([0.2, -1.2, 1.4], [0.4, 0, 0.6], [0.35, 0.33, 0.32], 45)]:
        wb.add_light(pos=pos, dir=(np.array(aim) - pos) / np.linalg.norm(np.array(aim) - pos),
                         diffuse=dif, specular=[0.4, 0.4, 0.4], cutoff=cut, exponent=6, castshadow=True)
    if studio:  # behind-the-scenes only: key + rim on the arm and camera
        for pos, aim, dif in [([0.45, 1.1, 1.3], [0.45, 0, 0.55], [0.95, 0.9, 0.85]),
                              ([-0.6, -0.7, 1.3], [0.4, 0, 0.6], [0.5, 0.6, 0.8]),
                              ([1.2, 0.6, 0.6], [0.55, 0, 0.55], [0.6, 0.5, 0.4])]:
            wb.add_light(pos=pos, dir=(np.array(aim) - pos) / np.linalg.norm(np.array(aim) - pos),
                         diffuse=dif, specular=[0.6, 0.6, 0.6], cutoff=40, exponent=2, castshadow=False)

    # camera rig on the flange: plate, a7R-ish body, 50 mm lens (flange frame: +z = optical axis, -x = camera top)
    l7 = spec.body("fr3_link7")
    rig = l7.add_body(name="rig", pos=[0, 0, 0.107])
    _geom(rig, type=C, size=[0.04, 0.006, 0], pos=[0, 0, 0.006], material="bodyblk", group=1)
    _geom(rig, type=Bx, size=[0.012, 0.035, 0.01], pos=[-0.03, 0, 0.02], material="bodyblk", group=1)
    _geom(rig, type=Bx, size=[0.048, 0.064, 0.037], pos=[-0.01, 0, 0.065], material="bodyblk", group=1)
    _geom(rig, type=Bx, size=[0.012, 0.018, 0.02], pos=[-0.065, 0, 0.065], material="bodyblk", group=1)   # EVF hump
    _geom(rig, type=C, size=[0.044, 0.054, 0], pos=[0, 0, 0.156], material="bodyblk", group=1)
    _geom(rig, type=C, size=[0.0445, 0.004, 0], pos=[0, 0, 0.14], material="orange", group=1)
    _geom(rig, type=C, size=[0.036, 0.002, 0], pos=[0, 0, 0.211], material="glass", group=1)

    cam = wb.add_camera(name="lens", pos=LENS, mode=mujoco.mjtCamLight.mjCAMLIGHT_FIXED)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = np.r_[RIGHT, UPV]
    cam.sensor_size = [SENSOR_W, SENSOR_W * H / W]
    cam.focal_length = [F_LEN, F_LEN]
    cam.principal_length = [0, 0]
    cam.resolution = [W, H]

    if markers is not None:  # aperture sample positions, for the behind-the-scenes shot
        for u, v in markers:
            _geom(wb, type=S, size=[0.006, 0, 0], pos=LENS + D * 0.02 + RIGHT * u + UPV * v, material="marker", group=4,
                  contype=0, conaffinity=0)

    m = spec.compile()
    d = mujoco.MjData(m)
    _pose_arm(m, d)
    info = dict(cam=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "lens"),
                z_king=float((np.array([sqx(3), sqy(4), TABLE_Z + 0.08]) - LENS) @ D),
                z_pawn=float((np.array([sqx(0), sqy(3), TABLE_Z + 0.05]) - LENS) @ D),
                z_queen=float((np.array([sqx(5), sqy(3), TABLE_Z + 0.08]) - LENS) @ D),
                z_fence=float((np.array([0.86, 0, TABLE_Z + 0.12]) - LENS) @ D),
                z_lights=float((np.array([2.9, 0, 0.95]) - LENS) @ D))
    return m, d, info


def _pose_arm(m, d):
    """IK: lens front (flange + 0.211 m along flange z) at LENS - small offset, flange z = D, flange -x = image up."""
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    Rt = np.c_[-UPV, np.cross(D, -UPV), D]
    target = LENS - D * 0.0
    lo, hi = m.jnt_range[:7, 0], m.jnt_range[:7, 1]

    def res(q):
        d.qpos[:7] = q
        mujoco.mj_kinematics(m, d)
        p = d.site_xpos[site] + d.site_xmat[site].reshape(3, 3)[:, 2] * 0.211
        R = d.site_xmat[site].reshape(3, 3)
        E = R.T @ Rt
        w = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        return np.r_[(p - target) * 10, w, 0.01 * (q - (lo + hi) / 2)]

    q0 = np.array([0, -0.3, 0, -2.0, 0, 1.9, 0.78])
    best = least_squares(res, np.clip(q0, lo + 1e-3, hi - 1e-3), bounds=(lo, hi))
    d.qpos[:7] = best.x
    mujoco.mj_forward(m, d)
    r = res(best.x)
    assert np.linalg.norm(r[:3] / 10) < 2e-3 and np.linalg.norm(r[3:6]) < 2e-2, f"IK failed {r[:6]}"
    return best.x
