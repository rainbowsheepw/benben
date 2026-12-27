"""grasp_air 失败诊断：advance/close 末端与真值方块偏差、估计偏差。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v073 as SK3

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
rng = np.random.default_rng(7000)
rows = []
for ep in range(30):
    end_pose = G.sample_end_pose(rng)
    ac = G.sample_air_cube(rng)
    target = np.array([0.30, 0.10])
    trace = []

    def rec(step, stage, dq, cb, vision, obs):
        if stage in ("advance", "close", "approach", "air_observe"):
            cube = E.cube_pos()
            est = cb.cube_est
            trace.append((stage, cube.copy(),
                          None if est is None else np.asarray(est).copy(),
                          E.tip_pos().copy(), float(E.DATA.qpos[5])))

    cb = SK3.CerebellumV073(models, target, [], record=rec,
                            rng=np.random.default_rng(7000 + ep))
    try:
        cb.reset(ac["pos"][:2], rng=np.random.default_rng(7000 + ep))
        r = cb.grasp_air(end_pose=end_pose, air_cube=ac)
        held = E.cube_pos()[2] > 0.055
        # close 阶段开始/结束时估计误差与末端对准误差
        close = [t for t in trace if t[0] == "close"]
        adv = [t for t in trace if t[0] == "advance"]
        def stats(seq):
            if not seq:
                return (np.nan,) * 4
            s, cube, est, tip, q5 = seq[len(seq) // 2]
            pitch = G.air_pitch_for_height(cube[2])
            goal = E.grasp_tip(cube, pitch)
            return (np.linalg.norm(tip - goal) * 100,
                    (np.linalg.norm(est - cube) * 100
                     if est is not None else np.nan),
                    (est[2] - cube[2]) * 100 if est is not None else np.nan,
                    q5)
        a, c0, c1 = stats(adv), stats(close[:5]), stats(close[-5:])
        rows.append(dict(held=held, adv_tip=a[0], adv_est=a[1],
                         adv_ez=a[2], close_tip=c0[0], close_est=c0[1],
                         close_ez=c0[2], end_tip=c1[0], end_est=c1[1]))
        print(ep, "held" if held else "EMPTY",
              "adv_tip=%.1f adv_est=%.1f ez=%.1f close_tip=%.1f "
              "close_est=%.1f ez=%.1f" % (a[0], a[1], a[2], c0[0],
                                          c0[1], c0[2]))
    finally:
        cb.close()
for k in rows[0]:
    if k == "held":
        continue
    for lab, sel in (("held", True), ("empty", False)):
        v = np.array([r[k] for r in rows if r["held"] == sel], float)
        print(k, lab, "mean=%.2f med=%.2f n=%d" %
              (np.nanmean(v), np.nanmedian(v), len(v)))
