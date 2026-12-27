import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v074 as SK4

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
rng = np.random.default_rng(7000)
rows = []
for ep in range(20):
    end_pose = G.sample_end_pose(rng)
    ac = G.sample_air_cube(rng)
    trace = []
    def rec(step, stage, dq, cb, vision, obs):
        cube = E.cube_pos()
        R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
        seat = R.T @ (cube - E.tip_pos())
        trace.append((stage, cube.copy(), seat.copy(),
                      float(E.DATA.qpos[5]), G.pitch_of_gripper()))
    cb = SK4.CerebellumV074(models, np.array([0.30, 0.10]), [],
                            record=rec,
                            rng=np.random.default_rng(7000 + ep))
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(7000 + ep))
        r = cb.grasp_air(end_pose=end_pose, air_cube=ac)
        held = E.cube_pos()[2] > 0.055
        close = [t for t in trace if t[0] == "close"]
        move = [t for t in trace if t[0] == "move_end_correct"]
        c = close[-1] if close else trace[-1]
        # move 中 cube z 首次低于 release z-5cm 的步
        fall = next((i for i, t in enumerate(move)
                     if t[1][2] < c[1][2] - 0.05), -1)
        rows.append(dict(held=held, seat_dev=np.linalg.norm(
            c[2] - E.GRASP_LOCAL) * 100, seat=c[2] * 100,
            q5=c[3], pitch=c[4], end_pitch=end_pose["pitch_deg"],
            air_z=ac["pos"][2] * 100, fall=fall, nmove=len(move)))
        print(ep, "held" if held else "EMPTY",
              "seat_dev=%.1f seat=%s q5=%.2f pitch=%.0f end_pitch=%.0f"
              " air_z=%.0f fall=%d/%d" %
              (rows[-1]["seat_dev"], np.round(c[2] * 100, 1), c[3],
               c[4], end_pose["pitch_deg"], ac["pos"][2] * 100,
               fall, len(move)))
    finally:
        cb.close()
for k in ("seat_dev", "q5", "pitch", "end_pitch", "air_z", "fall"):
    for lab, sel in (("held", True), ("empty", False)):
        v = np.array([r[k] for r in rows if r["held"] == sel], float)
        print(k, lab, "mean=%.2f med=%.2f n=%d" %
              (v.mean(), np.median(v), len(v)))
