"""v0.7.1 诊断3：carry early-exit 后 place_ground 段轨迹。
配置 ramp+early_exit+scheduler，20 集标准链，记录 place 段
tip/cube 真值与估计/q5，判定 place 失败模式。仅诊断。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import numpy as np

import skills_v07 as SK
import skills_v071 as SK1
import layout_simple as L
import expert_grasp as E

HERE = os.path.dirname(os.path.abspath(__file__))


def main(n=20):
    models = SK.load_skill_models()
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)][:n]
    out = []
    for i, (c, t, o) in enumerate(layouts):
        snaps = []

        def record(step, stage, dq, cb, vision, obs):
            snaps.append({
                "step": int(step), "stage": stage,
                "tip": [float(v) for v in E.tip_pos()],
                "cube_true": [float(v) for v in E.cube_pos()],
                "cube_est": None if cb.cube_est is None
                else [float(v) for v in cb.cube_est],
                "target_est": None if cb.target_est is None
                else [float(v) for v in cb.target_est],
                "q5": float(E.DATA.qpos[5])})

        r = SK1.run_episode_v071(models, c, t, o,
                                 rng=np.random.default_rng(5000 + i),
                                 record=record)
        segs, cur = [], []
        for s in snaps:
            if s["stage"] in ("place", "open", "retreat"):
                cur.append(s)
            elif cur:
                segs.append(cur); cur = []
        if cur:
            segs.append(cur)
        calls = [(x["skill"], x["status"], x.get("reason"))
                 for x in r["skill_calls"]]
        print(i, "placed", r["placed"], "err_cm",
              round(r["place_err"] * 100, 1), calls, flush=True)
        for seg in segs:
            place_seg = [s for s in seg if s["stage"] == "place"]
            if not place_seg:
                continue
            zt = [s["cube_true"][2] for s in place_seg]
            drop = next((k for k, z in enumerate(zt)
                         if z < 0.05 and max(zt[:k + 1]) > 0.10), None)
            info = {
                "ep": i, "place_steps": len(place_seg),
                "seg_steps": len(seg),
                "cube_z_start": zt[0], "cube_z_end": zt[-1],
                "drop_step": drop,
                "tip_z_start": place_seg[0]["tip"][2],
                "tip_z_min": min(s["tip"][2] for s in place_seg),
                "tip_z_end": place_seg[-1]["tip"][2],
                "cube_xy_dist_target_start_cm": float(np.linalg.norm(
                    np.array(place_seg[0]["cube_true"][:2])
                    - np.asarray(t)) * 100),
                "cube_xy_dist_target_end_cm": float(np.linalg.norm(
                    np.array(place_seg[-1]["cube_true"][:2])
                    - np.asarray(t)) * 100),
                "q5_start": place_seg[0]["q5"],
                "q5_end": place_seg[-1]["q5"],
                "cube_est_z_start": None
                if place_seg[0]["cube_est"] is None
                else place_seg[0]["cube_est"][2],
                "trace_every15": [
                    {"k": k,
                     "cube_z": round(place_seg[k]["cube_true"][2], 3),
                     "tip_z": round(place_seg[k]["tip"][2], 3),
                     "cube_dist_cm": round(float(np.linalg.norm(
                         np.array(place_seg[k]["cube_true"][:2])
                         - np.asarray(t)) * 100), 1),
                     "cube_est_z": None
                     if place_seg[k]["cube_est"] is None
                     else round(place_seg[k]["cube_est"][2], 3),
                     "q5": round(place_seg[k]["q5"], 3)}
                    for k in range(0, len(place_seg), 15)],
            }
            out.append(info)
            print("  ", json.dumps(info, ensure_ascii=False), flush=True)
    with open(os.path.join(HERE, "diag_place_v071.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
