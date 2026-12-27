"""v0.7.4 诊断：误差构成（真值仅诊断用，运行时不用）。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v073 as SK3
import layout_simple as L

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")

# --- grasp_ground 随机结束位姿 30
rng = np.random.default_rng(7000)
rows = []
for ep in range(30):
    end_pose = G.sample_end_pose(rng)
    cube_xy, tgt, obstacles = L.simple_layout(rng)
    cb = SK3.CerebellumV073(models, tgt, obstacles,
                            rng=np.random.default_rng(7000 + ep))
    try:
        cb.reset(cube_xy, rng=np.random.default_rng(7000 + ep))
        cb.search_observe()
        r = cb.grasp_ground(end_pose=end_pose)
        cube = E.cube_pos(); tip = E.tip_pos()
        goal = E.grasp_tip(end_pose["pos"],
                           np.radians(end_pose["pitch_deg"]))
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        seat = R.T @ (cube - tip)  # 方块在夹爪系位置 vs GRASP_LOCAL
        est = cb.cube_est
        rows.append(dict(
            held=cube[2] > 0.055,
            cube_err=np.linalg.norm(cube - end_pose["pos"]) * 100,
            tip_err=np.linalg.norm(tip - goal) * 100,
            est_err=(np.linalg.norm(est - cube) * 100
                     if est is not None else np.nan),
            seat_dev=np.linalg.norm(seat - E.GRASP_LOCAL) * 100,
            pitch_err=abs(G.pitch_of_gripper() - end_pose["pitch_deg"]),
            status=r["status"]))
    finally:
        cb.close()
for k in rows[0]:
    if k in ("held", "status"):
        continue
    v = np.array([r[k] for r in rows], float)
    vh = np.array([r[k] for r in rows if r["held"]], float)
    print(f"ground {k}: all mean={np.nanmean(v):.2f} med={np.nanmedian(v):.2f}"
          f" | held(n={len(vh)}) mean={np.nanmean(vh):.2f} med={np.nanmedian(vh):.2f}")
print("ground held", np.mean([r["held"] for r in rows]),
      "status ok", np.mean([r["status"] == "success" for r in rows]))

# --- grasp_air 30：失败在哪步
rng = np.random.default_rng(7000)
rows = []
for ep in range(30):
    end_pose = G.sample_end_pose(rng)
    ac = G.sample_air_cube(rng)
    target = np.array([0.30, 0.10])
    cb = SK3.CerebellumV073(models, target, [],
                            rng=np.random.default_rng(7000 + ep))
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(7000 + ep))
        r = cb.grasp_air(end_pose=end_pose, air_cube=ac)
        cube = E.cube_pos(); tip = E.tip_pos()
        goal = E.grasp_tip(end_pose["pos"],
                           np.radians(end_pose["pitch_deg"]))
        rows.append(dict(
            held=cube[2] > 0.055,
            cube_err=np.linalg.norm(cube - end_pose["pos"]) * 100,
            tip_err=np.linalg.norm(tip - goal) * 100,
            q5=float(E.DATA.qpos[5]),
            air_z=float(ac["pos"][2]),
            status=r["status"]))
    finally:
        cb.close()
for k in ("cube_err", "tip_err", "q5", "air_z"):
    v = np.array([r[k] for r in rows], float)
    vh = np.array([r[k] for r in rows if r["held"]], float)
    vn = np.array([r[k] for r in rows if not r["held"]], float)
    print(f"air {k}: all mean={v.mean():.2f} | held mean={vh.mean() if len(vh) else 0:.2f}"
          f" | notheld mean={vn.mean() if len(vn) else 0:.2f}")
print("air held", np.mean([r["held"] for r in rows]),
      "status ok", np.mean([r["status"] == "success" for r in rows]))

# --- home 现状
import env_v05 as V
cb = SK3.CerebellumV073(models, np.array([0.3, 0.1]), [],
                        rng=np.random.default_rng(1))
cb.reset(np.array([0.3, 0.0]), rng=np.random.default_rng(1))
print("reset q", E.DATA.qpos[:6].round(3), "tip", E.tip_pos().round(3))
r = cb.home()
print("home", r["status"], "q", E.DATA.qpos[:6].round(3),
      "tip", E.tip_pos().round(3), "pitch", round(G.pitch_of_gripper(), 1))
import wrist_camera_v3 as W3
cam, Rc = W3.camera_pose_v3()
print("cam", cam.round(3), "f", Rc[:, 0].round(3))
# search goal pose
for _ in range(60):
    dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH, gain_p=0.5, max_dq=0.05)
    dq[5] = np.clip(E.GRIP_OPEN - E.DATA.qpos[5], -0.08, 0.08)
    cb._execute(dq, "x")
print("search q", E.DATA.qpos[:6].round(3), "tip", E.tip_pos().round(3),
      "pitch", round(G.pitch_of_gripper(), 1))
cam, Rc = W3.camera_pose_v3()
print("cam", cam.round(3), "f", Rc[:, 0].round(3))
cb.close()
