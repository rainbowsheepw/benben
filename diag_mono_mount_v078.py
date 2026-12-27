"""离线诊断：同一帧不同相机位单目估计误差。

旧单目位 [-10,-5,0]t28 vs 对称左/右目（A/B 挂载），
在 grasp_air 三阶段帧上比较 estimate_v4 误差，判断挂载
平移本身对单目估计的伤害与偏差结构。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v076 as SK6
import wrist_camera_v3 as W3
import wrist_camera_v4 as W4
import wrist_stereo_v077 as ST7
import wrist_stereo_v078 as ST
from scan_air_v076 import make_specs, SEED

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
specs = make_specs(12, dr=False)
frames = []
for ep, (tgt, obs, ac, _) in enumerate(specs):
    rec = []

    def record(step, stage, dq, cb, vision, o):
        rec.append((stage, E.DATA.qpos.copy()))
    cb = SK6.CerebellumV076(models, tgt, obs, record=record,
                            rng=np.random.default_rng(SEED + ep))
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(SEED + ep))
        r = cb.grasp_air(
            end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
            air_cube=ac)
        if r.get("holding"):
            dest = ac["pos"] + np.array([-0.05, 0.08, 0.03])
            cb.carry_air_air(dest, 50.0)
    finally:
        cb.close()
    stages = [s for s, _ in rec]
    for stage, fracs in (("air_observe", [0.5]),
                         ("advance", [0.1, 0.3, 0.5, 0.7, 0.9]),
                         ("close", [0.5, 0.85]),
                         ("carry", [0.3, 0.6])):
        idx = [i for i, s in enumerate(stages) if s == stage]
        for fr in fracs:
            if idx:
                frames.append((stage,
                               rec[idx[int(fr * (len(idx) - 1))]][1],
                               tgt, obs))
print("frames", len(frames))

MOUNTS = {
    "old_mono": (np.array([-0.10, -0.05, 0.0]), 28.0),
    "A_left": (np.array([-0.10, -0.05, 0.015]), 28.0),
    "A_right": (np.array([-0.10, -0.05, -0.015]), 28.0),
    "B_left": (np.array([-0.10, -0.08, 0.015]), 34.0),
    "B_right": (np.array([-0.10, -0.08, -0.015]), 34.0),
    "B_center": (np.array([-0.10, -0.08, 0.0]), 34.0),
}
per = {k: {} for k in MOUNTS}
for stage, qpos, tgt, obs in frames:
    E.DATA.qpos[:] = qpos
    mujoco.mj_forward(E.MODEL, E.DATA)
    true = E.cube_pos().copy()
    Rg = E.DATA.site("gripperframe").xmat.reshape(3, 3)
    for name, (local, tilt_deg) in MOUNTS.items():
        tilt = np.radians(tilt_deg)
        f = Rg @ np.array([np.cos(tilt), np.sin(tilt), 0.0])
        f /= np.linalg.norm(f)
        d = np.cross(f, -Rg[:, 2]); d /= np.linalg.norm(d)
        r = np.cross(d, f)
        Rc = np.column_stack([f, r, d])
        cam = E.tip_pos() + Rg @ local
        img = ST._render_res(cam, Rc, tgt, obs,
                             np.random.default_rng(5), res=96)
        W3.CAM_LOCAL_V3 = local.copy()
        W3.EXTRA_TILT_DEG = tilt_deg
        est = W4.estimate_v4(img, plane_fusion=False)["cube"]
        if est is not None:
            per[name].setdefault(stage, []).append(est - true)
        else:
            per[name].setdefault(stage, [])
for name in MOUNTS:
    print(f"\n{name}")
    for stage, v in per[name].items():
        if v:
            v = np.array(v)
            err = np.linalg.norm(v, axis=1) * 100
            print(f"  {stage:12s} n={len(v):3d} err_med="
                  f"{np.median(err):.1f}cm bias_cm="
                  f"{np.round(v.mean(0)*100,1)}")
