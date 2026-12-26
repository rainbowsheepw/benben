"""v0.7.1 诊断2：carry 段逐歩轨迹（cube 真值 z / tip z / cube_est /
q5），判定方块何时脱落、是真滑脱还是视觉丢失误报 slip。仅诊断。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import numpy as np

import skills_v07 as SK
import layout_simple as L
import expert_grasp as E

HERE = os.path.dirname(os.path.abspath(__file__))


def main(n=12):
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
                "q5": float(E.DATA.qpos[5]),
            })

        r = SK.run_episode(models, c, t, o,
                           rng=np.random.default_rng(5000 + i),
                           record=record, finish_home=True)
        segs, cur = [], []
        for s in snaps:
            if s["stage"] == "carry":
                cur.append(s)
            elif cur:
                segs.append(cur); cur = []
        if cur:
            segs.append(cur)
        for seg in segs:
            zt = [s["cube_true"][2] for s in seg]
            # 脱落时刻：cube z 首次 <0.05 且此前曾 >0.10
            drop = next((k for k, z in enumerate(zt)
                         if z < 0.05 and max(zt[:k + 1]) > 0.10), None)
            est_none = [k for k, s in enumerate(seg)
                        if s["cube_est"] is None]
            low_est = [k for k, s in enumerate(seg)
                       if (s["cube_est"] or [0, 0, 0.02])[2] < 0.04]
            info = {
                "ep": i, "carry_steps": len(seg),
                "cube_z_true_start": zt[0], "cube_z_true_max": max(zt),
                "cube_z_true_end": zt[-1],
                "drop_step_in_seg": drop,
                "tip_z_at_drop": None if drop is None
                else seg[drop]["tip"][2],
                "tip_z_end": seg[-1]["tip"][2],
                "tip_z_min": min(s["tip"][2] for s in seg),
                "cube_est_none_frac": len(est_none) / len(seg),
                "cube_est_none_first": est_none[0] if est_none else None,
                "cube_est_low_first": low_est[0] if low_est else None,
                "q5_start": seg[0]["q5"], "q5_end": seg[-1]["q5"],
                "q5_min": min(s["q5"] for s in seg),
                "cube_true_xy_dist_target_at_drop_cm": None
                if drop is None else float(np.linalg.norm(
                    np.array(seg[drop]["cube_true"][:2])
                    - np.asarray(t)) * 100),
                "trace_every10": [
                    {"k": k, "cube_z": round(seg[k]["cube_true"][2], 3),
                     "tip_z": round(seg[k]["tip"][2], 3),
                     "cube_est_z": None if seg[k]["cube_est"] is None
                     else round(seg[k]["cube_est"][2], 3),
                     "q5": round(seg[k]["q5"], 3)}
                    for k in range(0, len(seg), 10)],
            }
            out.append(info)
            print(json.dumps(info, ensure_ascii=False), flush=True)
        # grasp 结束 q5 / cube z（判据 holding 可靠性）
        print(i, [(x["skill"], x["status"], x.get("reason"))
                  for x in r["skill_calls"]], flush=True)
    with open(os.path.join(HERE, "diag_trace_v071.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
