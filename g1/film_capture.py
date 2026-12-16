"""Record 25 fps transforms from 50 Hz Newton, including the fully simulated final grid."""
import numpy as np
import orange_justice as oj
from compare import test
from view_mesh import geometry

work = oj.OUT / 'film'
work.mkdir(exist_ok=True)
env = oj.DanceEnv(129,auto_reset=False,max_seconds=60,motion=oj.REFERENCE)
for it in [100,500,750,1100]:
    report, frames, _ = test(env, oj.BUNDLED/f'iteration{it}.npz')
    np.save(work/f'solo{it}.npy',np.stack(frames))
del env
env = oj.DanceEnv(1024,spacing=1.8,max_seconds=60,auto_reset=False,fixed_phase=0.,motion=oj.REFERENCE)
torch, device, policy, it = oj._load_policy(oj.BUNDLED/'iteration1100.npz')
assert it==1100
obs = env.reset_all()
worlds = np.lib.format.open_memmap(work/'worlds.npy',mode='w+',dtype='f4',shape=(158,1024,30,7))
failed = np.zeros(1024,bool)
with torch.inference_mode():
    for k in range(315):
        if k%2==0:
            worlds[k//2] = env.body_q().reshape(1024,30,7)
        action = policy.actor(policy.normalize(torch.from_numpy(obs).to(device))).cpu().numpy()
        obs, reward, done, terms = env.step(action)
        failed |= done==1
worlds.flush()
print('Crowd failures',failed.sum())
assert not failed.any() and np.isfinite(worlds).all()
print('Meshes', [len(i) for v,i in geometry(env.visual)])
