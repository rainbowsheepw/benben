"""v0.7.3 诊断：grasp_air 空中视觉高度估计系统性偏低约 4.5cm 根源。

在标准观测位、空中方块随机位姿下，对比：
- v3 估计 plane_fusion=True（DR 跟踪器实际行为：忽略开关）
- v3 估计 plane_fusion=False（名义空中模式）
- 质心射线 + 面积测距的各分量误差
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import mujoco
import expert_grasp as E
import env_v05 as V
import grasp_v07 as G
import wrist_camera_v3 as W3


def main(n=60, seed=33000):
    rng = np.random.default_rng(seed)
    rows = []
    for ep in range(n):
        ac = G.sample_air_cube(rng)
        target = np.array([0.30, 0.10])
        q_des = V.reset_v05(ac["pos"][:2], target, [],
                            rng=np.random.default_rng(seed + ep))
        hold = G.AirHold(ac)
        for _ in range(80):
            hold.apply()
            dq = E.ik_dq(V.SEARCH_GOAL, E.GRASP_PITCH)
            q_des = np.clip(q_des + dq, E.Q_MIN, E.Q_MAX)
            E.DATA.ctrl[:6] = q_des
            for _ in range(E.STEPS_PER_CTRL):
                hold.apply(dt=E.MODEL.opt.timestep)
                mujoco.mj_step(E.MODEL, E.DATA)
        true = E.cube_pos()
        img = W3.render_v3(target, [], rng=np.random.default_rng(ep))
        e_on = W3.estimate_v3(img, plane_fusion=True)["cube"]
        e_off = W3.estimate_v3(img, plane_fusion=False)["cube"]
        if e_on is None or e_off is None:
            continue
        rows.append((true, e_on, e_off))
        hold.release()
    print(f"n={len(rows)}")
    for name, idx in (("plane_fusion=ON (DR tracker actual)", 1),
                      ("plane_fusion=OFF (air nominal)", 2)):
        err = np.array([r[idx] - r[0] for r in rows]) * 100
        print(name)
        print("  bias cm xyz", np.round(err.mean(0), 2),
              "mae cm", np.round(np.abs(err).mean(0), 2),
              "z bias median", round(float(np.median(err[:, 2])), 2),
              "z err p10/p90", np.round(np.percentile(err[:, 2],
                                                     [10, 90]), 2))


if __name__ == "__main__":
    main()
