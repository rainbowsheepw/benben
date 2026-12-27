"""place 失败构成 + air close 末 q5/座位。真值仅诊断。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v074 as SK3
import layout_simple as L

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
rng = np.random.default_rng(999)
layouts = [L.simple_layout(rng) for _ in range(50)]
rows = []
for i, (c, t, o) in enumerate(layouts[:30]):
    trace = []
    def rec(step, stage, dq, cb, vision, obs):
        if stage in ("carry", "place", "open", "retreat"):
            trace.append((stage, E.cube_pos().copy(), E.tip_pos().copy(),
                          float(E.DATA.qpos[5]),
                          None if cb.target_est is None
                          else np.asarray(cb.target_est).copy(),
                          None if cb.cube_est is None
                          else np.asarray(cb.cube_est).copy()))
    cb = SK3.CerebellumV074(models, t, o, record=rec,
                            rng=np.random.default_rng(5000 + i))
    try:
        cb.reset(c, rng=np.random.default_rng(5000 + i))
        cb.search_observe()
        end_pose = G.carry_ready_end_pose(cb._cube()[:2])
        g = cb.grasp_ground(end_pose=end_pose)
        c_ = cb.carry_avoid()
        p = None
        if c_["status"] == "success":
            p = cb.place_ground()
        final = E.cube_pos()
        place = [x for x in trace if x[0] == "place"]
        opn = [x for x in trace if x[0] == "open"]
        rows.append(dict(
            carry=c_["status"], place=None if p is None else p["status"],
            reason=None if p is None else p.get("reason"),
            final_err=np.linalg.norm(final[:2] - t) * 100,
            final_z=final[2] * 100,
            tgt_est_err=(np.linalg.norm(place[-1][4] - t) * 100
                         if place and place[-1][4] is not None else np.nan),
            cube_xy_at_open=(np.linalg.norm(opn[0][1][:2] - t) * 100
                             if opn else np.nan),
            cube_z_at_open=opn[0][1][2] * 100 if opn else np.nan,
            q5_place_end=place[-1][3] if place else np.nan))
        print(i, rows[-1]["carry"], rows[-1]["place"], rows[-1]["reason"],
              "final=%.1f z=%.1f tgt_est=%.1f open_xy=%.1f open_z=%.1f"
              % (rows[-1]["final_err"], rows[-1]["final_z"],
                 rows[-1]["tgt_est_err"], rows[-1]["cube_xy_at_open"],
                 rows[-1]["cube_z_at_open"]))
    finally:
        cb.close()
ok = [r for r in rows if r["final_err"] < 6 and r["final_z"] < 5]
print("placed", len(ok), "/", len(rows))
for k in ("final_err", "tgt_est_err", "cube_xy_at_open", "cube_z_at_open"):
    for lab, sel in (("ok", ok), ("bad", [r for r in rows if r not in ok])):
        v = np.array([r[k] for r in sel], float)
        print(k, lab, "mean=%.2f med=%.2f n=%d" %
              (np.nanmean(v), np.nanmedian(v), len(v)))
