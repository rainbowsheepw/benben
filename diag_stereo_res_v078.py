"""双目分辨率/特征诊断：96 vs 192px，质心/bbox/极值平均。

合成图 96px 时小基线视差仅 5-11px，像素量化主导深度
误差；真机双目模组 720p 级，估计端可用更高分辨率。
本脚本在视野内协议下比较分辨率与特征提取。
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


def render_res(cam, Rc, target, rng, res):
    old_img, old_f = W3.IMG, W3.F_PX
    W3.IMG = res
    W3.F_PX = old_f * res / old_img
    try:
        return ST7._render_from(cam, Rc, target, [], rng)
    finally:
        W3.IMG, W3.F_PX = old_img, old_f


def features(img, res):
    m = W3._mask(img, "cube")
    n = int(m.sum())
    if n < 6 * (res // 96) ** 2:
        return None
    vs, us = np.nonzero(m)
    if us.min() <= 1 or us.max() >= res - 2 \
            or vs.min() <= 1 or vs.max() >= res - 2:
        return None
    return {
        "centroid": np.array([us.mean(), vs.mean()]),
        "bbox": np.array([(us.min() + us.max()) / 2,
                          (vs.min() + vs.max()) / 2]),
        "u_min": np.array([us.min(), vs.mean()]),
        "u_max": np.array([us.max(), vs.mean()]),
        "n": n}


def main():
    set_observe_pose()
    target = np.array([0.30, -0.10])
    center, tilt = ST.CENTER_LOCAL, ST.TILT_DEG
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
    print("samples", len(samples))
    for res in (96, 192, 288):
        f_px = W3.F_PX * res / 96
        for b in (0.025, 0.03, 0.035):
            rows = {k: [] for k in
                    ("centroid", "bbox", "extremes", "bbox_ext")}
            for i, (pos, quat) in enumerate(samples):
                E.DATA.qpos[6:9] = pos
                E.DATA.qpos[9:13] = quat
                mujoco.mj_forward(E.MODEL, E.DATA)
                (cl, Rcl), (cr, _) = ST.stereo_poses(center, tilt, b)
                il = render_res(cl, Rcl, target,
                                np.random.default_rng(100 + i), res)
                ir = render_res(cr, Rcl, target,
                                np.random.default_rng(200 + i), res)
                # _mask/uv 用 res 坐标系：临时切 IMG 供 features 边界
                vl, vr = features(il, res), features(ir, res)
                if vl is None or vr is None:
                    continue
                if min(vl["n"], vr["n"]) / max(vl["n"], vr["n"]) < 0.65:
                    continue
                # triangulate 用 96 坐标系：uv 缩回
                s = 96 / res
                for k in ("centroid", "bbox"):
                    est = ST7.triangulate(
                        cl, Rcl, vl[k] * s, cr, Rcl, vr[k] * s,
                        W3.F_PX)
                    if est is not None:
                        rows[k].append(est - pos)
                pts = []
                for k in ("u_min", "u_max"):
                    est = ST7.triangulate(
                        cl, Rcl, vl[k] * s, cr, Rcl, vr[k] * s,
                        W3.F_PX)
                    if est is not None:
                        pts.append(est)
                if pts:
                    rows["extremes"].append(np.mean(pts, 0) - pos)
                    est_b = ST7.triangulate(
                        cl, Rcl, vl["bbox"] * s, cr, Rcl,
                        vr["bbox"] * s, W3.F_PX)
                    rows["bbox_ext"].append(
                        (np.mean(pts, 0) + est_b) / 2 - pos)
            print(f"\nres={res} b={b*100:g}cm")
            for k, v in rows.items():
                if v:
                    v = np.array(v)
                    print(f"  {k:10s} n={len(v):2d} "
                          f"z_bias={v[:,2].mean()*100:+.2f}cm "
                          f"z_mae={np.abs(v[:,2]).mean()*100:.2f}cm "
                          f"xyz_mae={np.linalg.norm(v,axis=1).mean()*100:.2f}cm")


if __name__ == "__main__":
    main()
