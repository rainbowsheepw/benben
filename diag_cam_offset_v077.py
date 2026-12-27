"""相机安装偏移诊断：原生渲染量化支架/夹爪遮挡 vs cam_local。"""
import os
os.environ.setdefault("BENBEN_SCENE", "scene_v073.xml")
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

import expert_grasp as E
import grasp_v07 as G
import skills_v07 as SK
import skills_v076 as SK6
import wrist_camera_v3 as W3
import layout_simple as L
from render_stereo_v077 import render_eye, seg_stats, font

models = SK.load_skill_models("skill_models_v0.7.3_selected.pkl")
rng = np.random.default_rng(8000)
cube_xy, tgt, obs = L.simple_layout(rng)
ac = G.sample_air_cube(rng)
rec = []
cb = SK6.CerebellumV076(
    models, tgt, obs,
    record=lambda s, st, dq, c, v, o: rec.append((st, E.DATA.qpos.copy())),
    rng=np.random.default_rng(8000))
cb.reset(ac["pos"][:2], rng=np.random.default_rng(8000))
r = cb.grasp_air(end_pose=G.carry_ready_end_pose(ac["pos"][:2]),
                 air_cube=ac)
cb.close()
print("grasp", r["status"])
idx = [i for i, (s, _) in enumerate(rec) if s == "close"]
qpos = rec[idx[int(0.85 * (len(idx) - 1))]][1]
renderer = mujoco.Renderer(E.MODEL, height=360, width=360)
tiles = []
for local in ([-0.10, -0.05, 0], [-0.10, -0.065, 0],
              [-0.10, -0.08, 0], [-0.085, -0.065, 0],
              [-0.07, -0.065, 0], [-0.085, -0.08, 0]):
    W3.CAM_LOCAL_V3 = np.array(local, float)
    E.DATA.qpos[:] = qpos
    mujoco.mj_forward(E.MODEL, E.DATA)
    cam, Rc = W3.camera_pose_v3()
    img = render_eye(renderer, cam, Rc)
    seg = render_eye(renderer, cam, Rc, segmentation=True)
    st = seg_stats(seg)
    print(local, {k: st[k] for k in
                  ("gripper", "moving_jaw_so101_v1", "cube")},
          flush=True)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 360, 30], fill=(0, 0, 0))
    d.text((8, 5), f"cam_local={local}", font=font(17),
           fill=(255, 255, 255))
    tiles.append(im)
sheet = Image.new("RGB", (1080, 720))
for i, im in enumerate(tiles):
    sheet.paste(im, ((i % 3) * 360, (i // 3) * 360))
sheet.save(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "cam_offset_diag_v077.png"))
print("saved")
