"""诊断：grasp_air 各阶段 cube_est 误差，单目 vs 新双目 B。

记录每步 stage/cube_est/真值，汇总阶段误差中位/均值，
定位双目估计污染伺服的阶段（近距遮挡？）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v076 as SK6
import skills_v078 as SK8
from scan_air_v076 import make_specs, SEED

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
specs = make_specs(12, dr=False)
for name, cls in (("mono", SK6.CerebellumV076),
                  ("stereoB", SK8.CerebellumV078)):
    per = {}
    held = []
    for ep, (tgt, obs, ac, _) in enumerate(specs):
        rec = []

        def record(step, stage, dq, cb, vision, o):
            if cb.cube_est is not None:
                rec.append((stage, np.asarray(cb.cube_est).copy(),
                            E.cube_pos().copy(),
                            getattr(vision, "stereo_ok", 0)))
        cb = cls(models, tgt, obs, record=record,
                 rng=np.random.default_rng(SEED + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(SEED + ep))
            r = cb.grasp_air(
                end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                air_cube=ac)
            held.append(bool(r.get("holding")))
        finally:
            cb.close()
        for stage, est, true, _ in rec:
            per.setdefault(stage, []).append(est - true)
    print(f"\n{name} held={np.mean(held):.2f} n=12")
    for stage, v in per.items():
        v = np.array(v)
        err = np.linalg.norm(v, axis=1) * 100
        print(f"  {stage:12s} n={len(v):5d} err_med={np.median(err):.1f}cm "
              f"err_mean={err.mean():.1f}cm "
              f"bias_cm={np.round(v.mean(0)*100,1)}")
