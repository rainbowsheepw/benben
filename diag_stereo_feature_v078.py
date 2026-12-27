"""双目特征点诊断：质心 vs bbox 中心 vs 质心+填充门控。

小基线下 mask 质心视差有系统偏差（遮挡截断+立方体剪影
视角相关），深度误差被 1/b 放大。比较特征提取变体在
视野内协议（seed777）下的 z 偏差/MAE 与门控通过率。
"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import mujoco

import expert_grasp as E
import grasp_v07 as G
import wrist_camera_v3 as W3
import wrist_stereo_v077 as ST7
import wrist_stereo_v078 as ST
from validate_stereo_v078 import set_observe_pose


def uv_variants(img):
    m = W3._mask(img, "cube")
    n = int(m.sum())
    if n < 6:
        return None
    vs, us = np.nonzero(m)
    if us.min() <= 1 or us.max() >= W3.IMG - 2 \
            or vs.min() <= 1 or vs.max() >= W3.IMG - 2:
        return None
    w = us.max() - us.min() + 1
    h = vs.max() - vs.min() + 1
    return {
        "centroid": np.array([us.mean(), vs.mean()]),
        "bbox": np.array([(us.min() + us.max()) / 2,
                          (vs.min() + vs.max()) / 2]),
        # u 用 bbox（视差方向抗遮挡），v 用质心
        "bbox_u": np.array([(us.min() + us.max()) / 2, vs.mean()]),
        "n": n, "fill": n / (w * h), "w": w, "h": h}


def main():
    set_observe_pose()
    target = np.array([0.30, -0.10])
    mounts = {
        "A_-10_-5_t28": (np.array([-0.10, -0.05, 0.0]), 28.0),
        "B_-10_-8_t34": (np.array([-0.10, -0.08, 0.0]), 34.0),
    }
    for mname, (center, tilt) in mounts.items():
        (cam_l0, Rc), _ = ST.stereo_poses(center, tilt, 0.025)
        cam_c = cam_l0 + Rc[:, 1] * 0.0125
        rng = np.random.default_rng(777)
        samples = []
        for i in range(60):
            dist = rng.uniform(0.15, 0.42)
            off = rng.normal(0, 0.035, 2)
            pos = cam_c + Rc @ np.array([dist, off[0], off[1]])
            if pos[2] < 0.05:
                continue
            ac = G.sample_air_cube(rng)
            samples.append((pos, ac["quat"]))
        for b in (0.02, 0.025, 0.03, 0.035):
            rows = {k: [] for k in
                    ("centroid", "bbox", "bbox_u",
                     "centroid_fill70", "bbox_fill70")}
            disps = []
            for i, (pos, quat) in enumerate(samples):
                E.DATA.qpos[6:9] = pos
                E.DATA.qpos[9:13] = quat
                mujoco.mj_forward(E.MODEL, E.DATA)
                (cl, Rcl), (cr, _) = ST.stereo_poses(center, tilt, b)
                il = ST7._render_from(cl, Rcl, target, [],
                                      np.random.default_rng(100 + i))
                ir = ST7._render_from(cr, Rcl, target, [],
                                      np.random.default_rng(200 + i))
                vl, vr = uv_variants(il), uv_variants(ir)
                if vl is None or vr is None:
                    continue
                if min(vl["n"], vr["n"]) / max(vl["n"], vr["n"]) < 0.65:
                    continue
                disps.append(vl["centroid"][0] - vr["centroid"][0])
                for k in ("centroid", "bbox", "bbox_u"):
                    est = ST7.triangulate(
                        cl, Rcl, vl[k], cr, Rcl, vr[k], W3.F_PX)
                    if est is not None:
                        rows[k].append(est - pos)
                if vl["fill"] >= 0.7 and vr["fill"] >= 0.7:
                    for k, src in (("centroid_fill70", "centroid"),
                                   ("bbox_fill70", "bbox")):
                        est = ST7.triangulate(
                            cl, Rcl, vl[src], cr, Rcl, vr[src],
                            W3.F_PX)
                        if est is not None:
                            rows[k].append(est - pos)
            print(f"\n{mname} b={b*100:g}cm disp_mean="
                  f"{np.mean(disps):.2f}px n_gate={len(disps)}")
            for k, v in rows.items():
                if v:
                    v = np.array(v)
                    print(f"  {k:16s} n={len(v):2d} "
                          f"z_bias={v[:,2].mean()*100:+.2f}cm "
                          f"z_mae={np.abs(v[:,2]).mean()*100:.2f}cm "
                          f"xyz_mae={np.linalg.norm(v,axis=1).mean()*100:.2f}cm")


if __name__ == "__main__":
    main()
