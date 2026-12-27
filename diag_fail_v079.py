"""v0.7.9 失败归因：grasp_air 单目 v0.7.6 vs 双目 v0.7.8 配对。

用法: python diag_fail_v079.py <mono|stereo> <n> <std|dr>
逐集记录阶段快照（真值仅诊断）：advance 末/close 首末的
估计误差、座位 local、q5、close 期间方块位移、松手后持物、
最终持物。写 eval_parts/v079_fail_<variant>_<std|dr>.json，
分类在分析端做（规则可调不重跑）。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import json
import sys
import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v076 as SK6
import skills_v078 as SK8
from scan_air_v076 import make_specs, SEED

HERE = os.path.dirname(os.path.abspath(__file__))
models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")


def run(variant, n, dr):
    cls = SK6.CerebellumV076 if variant == "mono" \
        else SK8.CerebellumV078
    specs = make_specs(n, dr=dr)
    rows = []
    for ep, (tgt, obs, ac, drspec) in enumerate(specs):
        snaps = {}

        def record(step, stage, dq, cb, vision, o):
            true = E.cube_pos().copy()
            R = E.DATA.site("gripperframe").xmat.reshape(3, 3)
            local = R.T @ (true - E.tip_pos())
            est = None if cb.cube_est is None \
                else np.asarray(cb.cube_est, float)
            snap = {
                "step": int(step), "stage": stage,
                "true": true.tolist(),
                "est_err_cm": None if est is None else
                ((est - true) * 100).tolist(),
                "local_cm": (local * 100).tolist(),
                "q5": float(E.DATA.qpos[5]),
                "tip": E.tip_pos().tolist()}
            snaps.setdefault(stage, []).append(snap)

        cb = cls(models, tgt, obs, dr=drspec, record=record,
                 rng=np.random.default_rng(SEED + ep))
        try:
            cb.reset(ac["pos"][:2],
                     rng=np.random.default_rng(SEED + ep))
            r = cb.grasp_air(
                end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                air_cube=ac)
        finally:
            cb.close()

        def first(stage):
            s = snaps.get(stage)
            return s[0] if s else None

        def last(stage):
            s = snaps.get(stage)
            return s[-1] if s else None

        adv, clo_f, clo_l = last("advance"), first("close"), \
            last("close")
        mec = first("move_end_correct")
        # 松手后持物：move_end 首帧方块仍在颚内且 q5 未闭死
        held_release = bool(
            mec and mec["q5"] > 0.10
            and abs(mec["local_cm"][0] + 1.4) < 3.5
            and abs(mec["local_cm"][2] - 0.5) < 3.5
            and mec["true"][2] > 0.05)
        close_disp = None
        if clo_f and clo_l:
            close_disp = float(np.linalg.norm(
                np.array(clo_l["true"]) - np.array(clo_f["true"]))
                * 100)
        rows.append({
            "ep": ep, "holding": bool(r.get("holding")),
            "success": r["status"] == "success",
            "hand_contact": bool(r.get("hand_contact")),
            "hand_min_cm": r.get("hand_min_dist_cm"),
            "pen_mm": r.get("max_penetration_mm"),
            "retries": r.get("air_retries"),
            "seat_depth_cm": r.get("seat_depth_cm"),
            "seat_z_cm": r.get("seat_z_cm"),
            "held_after_release": held_release,
            "close_disp_cm": close_disp,
            "adv_est_err_cm": adv["est_err_cm"] if adv else None,
            "adv_local_cm": adv["local_cm"] if adv else None,
            "close_first_est_err_cm":
                clo_f["est_err_cm"] if clo_f else None,
            "close_first_local_cm":
                clo_f["local_cm"] if clo_f else None,
            "close_last_local_cm":
                clo_l["local_cm"] if clo_l else None,
            "close_last_q5": clo_l["q5"] if clo_l else None,
            "mec_local_cm": mec["local_cm"] if mec else None,
            "mec_q5": mec["q5"] if mec else None,
            "air_cube_pos": ac["pos"].tolist()})
        print(variant, "dr" if dr else "std", ep,
              rows[-1]["holding"], flush=True)
    out = {"variant": variant, "n": n, "dr": dr,
           "held_rate": float(np.mean([r["holding"] for r in rows])),
           "rows": rows}
    os.makedirs(os.path.join(HERE, "eval_parts"), exist_ok=True)
    fn = os.path.join(HERE, "eval_parts",
                      f"v079_fail_{variant}_{'dr' if dr else 'std'}.json")
    json.dump(out, open(fn, "w"), ensure_ascii=False, indent=2)
    print("RESULT", variant, "dr" if dr else "std",
          "held", out["held_rate"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3] == "dr")
