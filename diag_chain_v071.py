"""v0.7.1 诊断：20 集标准组合链逐技能记录，定位 carry 成功率 0 根因。

记录每技能 status/reason；carry 段逐段统计 tip 与 target_est 距离
(起/末/最小)、cube_z_est、holding(qpos5)、真实 cube 位置(仅诊断)。
布局与 eval_chain_v07 相同生成方式 seed999 前 20 个。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v05_fixed.xml")
import json
import numpy as np

import skills_v07 as SK
import layout_simple as L
import expert_grasp as E

HERE = os.path.dirname(os.path.abspath(__file__))


def main(n=20):
    models = SK.load_skill_models()
    rng = np.random.default_rng(999)
    layouts = [L.simple_layout(rng) for _ in range(50)][:n]
    episodes = []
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
        # 切分 carry 段
        carry_segs, cur = [], []
        for s in snaps:
            if s["stage"] == "carry":
                cur.append(s)
            elif cur:
                carry_segs.append(cur); cur = []
        if cur:
            carry_segs.append(cur)
        seg_info = []
        for seg in carry_segs:
            dists = []
            for s in seg:
                te = s["target_est"] or [0.28, 0.0]
                dists.append(float(np.linalg.norm(
                    np.array(s["tip"][:2]) - np.array(te))))
            last = seg[-1]
            te = last["target_est"] or [0.28, 0.0]
            seg_info.append({
                "steps": len(seg),
                "tip_target_est_start_m": dists[0],
                "tip_target_est_end_m": dists[-1],
                "tip_target_est_min_m": min(dists),
                "argmin_step_in_seg": int(np.argmin(dists)),
                "cube_true_end": last["cube_true"],
                "cube_true_xy_dist_target_m": float(np.linalg.norm(
                    np.array(last["cube_true"][:2]) - np.asarray(t))),
                "cube_true_z_min_after30": float(min(
                    s["cube_true"][2] for s in seg[30:])) if len(seg) > 30
                else float(min(s["cube_true"][2] for s in seg)),
                "cube_est_end": last["cube_est"],
                "target_est_end": te,
                "target_est_err_m": float(np.linalg.norm(
                    np.array(te) - np.asarray(t))),
                "q5_end": last["q5"],
                "holding_criterion": bool(last["q5"] > E.GRIP_CLOSE + 0.03),
                "near_criterion": bool(dists[-1] < 0.10),
            })
        ep = {"i": i, "cube_xy": [float(v) for v in c],
              "target": [float(v) for v in t],
              "lifted": r["lifted"], "placed": r["placed"],
              "place_err_m": r["place_err"], "attempts": r["attempts"],
              "collided": r["collided"],
              "skill_calls": [{k: v for k, v in x.items()
                               if k != "report"}
                              for x in r["skill_calls"]],
              "carry_segments": seg_info}
        episodes.append(ep)
        print(i, "lift", r["lifted"], "placed", r["placed"],
              [(x["skill"], x["status"], x.get("reason"))
               for x in r["skill_calls"]], flush=True)
        for s in seg_info:
            print("  carry steps", s["steps"],
                  "tip-tgtEst start/end/min cm",
                  [round(s[k] * 100, 1) for k in
                   ("tip_target_est_start_m", "tip_target_est_end_m",
                    "tip_target_est_min_m")],
                  "argmin", s["argmin_step_in_seg"],
                  "cubeTrueDist cm",
                  round(s["cube_true_xy_dist_target_m"] * 100, 1),
                  "cubeZtrueEnd", round(s["cube_true_end"][2], 3),
                  "cubeZestEnd", None if s["cube_est_end"] is None
                  else round(s["cube_est_end"][2], 3),
                  "q5", round(s["q5_end"], 3),
                  "hold", s["holding_criterion"],
                  "near", s["near_criterion"],
                  "tgtEstErr cm", round(s["target_est_err_m"] * 100, 1),
                  flush=True)

    def agg(skill):
        calls = [x for e in episodes for x in e["skill_calls"]
                 if x["skill"] == skill]
        return {"calls": len(calls),
                "success": sum(x["status"] == "success" for x in calls),
                "reasons": {str(x.get("reason")): sum(
                    1 for y in calls if y.get("reason") == x.get("reason"))
                    for x in calls}}

    segs = [s for e in episodes for s in e["carry_segments"]]
    summary = {
        "n": n,
        "lift_rate": float(np.mean([e["lifted"] for e in episodes])),
        "place_rate": float(np.mean([e["placed"] for e in episodes])),
        "skills": {s: agg(s) for s in
                   ["search_observe", "grasp_ground", "carry_avoid",
                    "place_ground", "retry", "home"]},
        "carry_segments": {
            "n": len(segs),
            "holding_true": sum(s["holding_criterion"] for s in segs),
            "near_true": sum(s["near_criterion"] for s in segs),
            "both_true": sum(s["holding_criterion"] and s["near_criterion"]
                             for s in segs),
            "min_dist_lt_10cm": sum(s["tip_target_est_min_m"] < 0.10
                                    for s in segs),
            "end_dist_cm_median": float(np.median(
                [s["tip_target_est_end_m"] for s in segs]) * 100)
            if segs else None,
            "min_dist_cm_median": float(np.median(
                [s["tip_target_est_min_m"] for s in segs]) * 100)
            if segs else None,
            "cube_true_dist_cm_median": float(np.median(
                [s["cube_true_xy_dist_target_m"] for s in segs]) * 100)
            if segs else None,
            "target_est_err_cm_median": float(np.median(
                [s["target_est_err_m"] for s in segs]) * 100)
            if segs else None,
            "q5_end_median": float(np.median(
                [s["q5_end"] for s in segs])) if segs else None,
            "steps_median": float(np.median(
                [s["steps"] for s in segs])) if segs else None,
        },
        "search_err_cm": [round(x["search_err_m"] * 100, 1)
                          for e in episodes for x in e["skill_calls"]
                          if x["skill"] == "search_observe"],
        "search_visible": [x["cube_visible"] for e in episodes
                           for x in e["skill_calls"]
                           if x["skill"] == "search_observe"],
    }
    print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
    with open(os.path.join(HERE, "diag_chain_v071.json"), "w") as f:
        json.dump({"summary": summary, "episodes": episodes}, f,
                  ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
