import os
os.environ.setdefault("BENBEN_SCENE","scene_v05_fixed.xml")
import numpy as np, skills_v07 as SK, grasp_v07 as G, expert_grasp as E
models=SK.load_skill_models()
d=np.load("bc_dataset_v0.7_air_v3.npz"); X,Y=d["X"],d["Y"]
print("train X mean",np.round(X.mean(0),3))
print("train X std",np.round(X.std(0),3))
print("train Y std",np.round(Y.std(0),4))
rng=np.random.default_rng(7100)
end_pose=G.sample_end_pose(rng); ac=G.sample_air_cube(rng)
cb=SK.Cerebellum(models,np.array([0.3,0.1]),[],rng=np.random.default_rng(7100))
cb.reset(ac["pos"][:2],rng=np.random.default_rng(7100))
print("ac",ac["pos"],"end",end_pose)
print(cb.search_observe(air=True))
# obs at approach
cb.vision.plane_fusion=False
for i in range(5):
    cb._vision_update()
    o=G.make_obs_grasp("approach",1,cb.cube_est,cb.target_est,cb.obs_est,cb.vision.cube_vel,end_pose)
    print("obs",np.round(o,3))
    print("policy dq",np.round(SK.fast_predict(models["grasp_air"],o),4))
    ex=G.ExpertGraspAir(end_pose); hold=G.AirHold(ac)
    print("expert dq",np.round(ex.step()[0],4),"tip",np.round(E.tip_pos(),3),"cube",np.round(E.cube_pos(),3))
    break
