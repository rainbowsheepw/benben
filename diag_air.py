import os
os.environ.setdefault("BENBEN_SCENE","scene_v05_fixed.xml")
import numpy as np, skills_v07 as SK, grasp_v07 as G, expert_grasp as E
models=SK.load_skill_models()
rng=np.random.default_rng(7100)
# replicate eval first eps: end_pose then ac? eval: end_pose first, then ac
for ep in range(3):
    end_pose=G.sample_end_pose(rng); ac=G.sample_air_cube(rng)
    cb=SK.Cerebellum(models,np.array([0.3,0.1]),[],rng=np.random.default_rng(7100+ep))
    cb.reset(ac["pos"][:2],rng=np.random.default_rng(7100+ep))
    print(ep,"ac",np.round(ac["pos"],3),"end",np.round(end_pose["pos"],3),round(end_pose["pitch_deg"]))
    print(" search",cb.search_observe()["status"],"cube_est",cb.cube_est,"tip",np.round(E.tip_pos(),3))
    orig=cb._act
    def act(stage,skill=None,end_pose=None,orig=orig,cb=cb):
        orig(stage,skill=skill,end_pose=end_pose)
        if cb.step_count%40==0:
            print(" ",cb.step_count,stage,"tip",np.round(E.tip_pos(),3),
                  "cube_est",None if cb.cube_est is None else np.round(cb.cube_est,3),
                  "true",np.round(E.cube_pos(),3),"q5",round(float(E.DATA.qpos[5]),2))
    cb._act=act
    print(" grasp_air",cb.grasp_air(end_pose=end_pose,air_cube=ac))
    cb.close()
