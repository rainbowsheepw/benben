import os
os.environ.setdefault("BENBEN_SCENE","scene_v05_fixed.xml")
import numpy as np, skills_v07 as SK, grasp_v07 as G, expert_grasp as E
import train_v07 as TR
models=SK.load_skill_models()
rng=np.random.default_rng(7200)
for i in range(8):
    pose=G.sample_end_pose(rng)
    cube_pos=np.array([rng.uniform(0.22,0.32),rng.uniform(-0.12,0.12),0.17])
    cb=SK.Cerebellum(models,np.array([0.3,0.1]),[],rng=np.random.default_rng(7200+i))
    TR.setup_holding(cb,cube_pos,np.random.default_rng(7200+i))
    print(i,"start cube",np.round(E.cube_pos(),3),"pose",np.round(pose["pos"],3),round(pose["pitch_deg"]))
    for t in range(200):
        dq=TR.expert_place_air_dq("move_end",pose,t)
        cb._execute(dq,"move_end")
        goal=E.grasp_tip(np.asarray(pose["pos"],float),np.radians(pose["pitch_deg"]))
        if np.linalg.norm(goal-E.tip_pos())<0.02 and t>12: break
    cb._vision_update()
    print("  expert t",t,"truth err cm",round(np.linalg.norm(E.cube_pos()-pose["pos"])*100,1),
          "est err cm",round(np.linalg.norm(cb.cube_est-pose["pos"])*100,1),
          "tip err cm",round(np.linalg.norm(goal-E.tip_pos())*100,1),
          "cube",np.round(E.cube_pos(),3))
    cb.close()
