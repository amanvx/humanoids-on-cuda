"""Compare saved G1 controllers on identical starts, with resets disabled."""
import argparse
import json
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg as ff
import orange_justice as oj


def test(env, checkpoint):
    torch, device, policy, iteration = oj._load_policy(checkpoint)
    env.seed = 712
    env.fixed_phase = -1.
    env.reset_all()
    # Robot zero always starts on the first frame, the rest use matched random phases.
    env.fixed_phase = 0.
    obs = env.reset_where(np.arange(env.n) == 0)
    phases = env.phase0.numpy().copy()
    steps = round(env.period/oj.CTRL_DT)
    frames = []
    first = np.full(env.n, steps+1, dtype=int)
    score = np.zeros(env.n)
    with torch.inference_mode():
        for k in range(steps):
            if k%2 == 0:
                pose = env.body_q().reshape(env.n,oj.NB,7)[0].copy()
                pose[:,:2] += .5*(env.grid-1)*env.spacing
                frames.append(pose)
            act = policy.actor(policy.normalize(torch.from_numpy(obs).to(device))).cpu().numpy()
            obs, rew, done, terms = env.step(act)
            score += np.where(first > steps, rew, 0.)
            first[(done == 1) & (first > steps)] = k+1
    sec = np.minimum(first,steps)*oj.CTRL_DT
    report = dict(iteration=int(iteration), worlds=env.n, period=env.period,
                  start_failure_s=float(sec[0]) if first[0]<=steps else None,
                  random_starts=env.n-1, random_survivors=int((first[1:]>steps).sum()),
                  random_mean_s=float(sec[1:].mean()), random_median_s=float(np.median(sec[1:])),
                  random_reward_per_step=float(score[1:].mean()/steps))
    print(json.dumps(report), flush=True)
    assert np.isfinite(score).all() and np.isfinite(frames).all()
    return report, frames, phases


def render(env, runs, output):
    renderer = oj.Hm.Renderer(oj._Layout(1,1.7,env.visual), 640, 540, ss=1)
    fonts = [ImageFont.truetype("C:/Windows/Fonts/"+name+".ttf",size) for name,size in
             [('segoeuib',26),('segoeui',18),('segoeuib',18),('segoeui',15)]]
    writer = ff.write_frames(str(output), (1280,720), fps=25, quality=8)
    writer.send(None)
    try:
        for i in range(len(runs[0][1])):
            t = i/25
            canvas = Image.new("RGB",(1280,720),"#10161f")
            draw = ImageDraw.Draw(canvas)
            for col,(stats,frames,_) in enumerate(runs):
                x = 640*col
                color = "#ffab66" if not col else "#66e4c0"
                pose = frames[i]
                im = renderer(pose, (3.28,.88,1.08), (0.,0.,.72), fov=35)
                canvas.paste(im,(x,86))
                draw.text((x+30,12), f"Iteration {stats['iteration']:,}",font=fonts[0],fill=color)
                draw.text((x+30,50), "Unitree G1   /   PPO   /   No resets",font=fonts[1],fill="#c2cfdd")
                hit = stats['start_failure_s']
                failed = hit is not None and t>=hit
                label = f"Failed at {hit:.2f} s" if failed else "Tracking"
                draw.text((x+610,29),label,anchor="ra",font=fonts[2],fill="#ff897c" if failed else "#d5efed")
                draw.rectangle((x,626,x+639,630),fill="#354455")
                draw.rectangle((x,626,x+int(639*(i+1)/len(frames)),630),fill=color)
                draw.text((x+30,642), f"Mean time across {stats['random_starts']} random starts    {stats['random_mean_s']:.2f} s",
                          font=fonts[1],fill="white")
            draw.line((639,0,639,676),fill="#283342",width=2)
            draw.text((30,685),"Orange justice by Coldary   /   CC BY 4.0   /   Retargeted to Unitree G1",font=fonts[3],fill="#a9bbcf")
            draw.text((1250,685),f"Newton XPBD     {t:.2f} / {env.period:.2f} s",anchor="ra",font=fonts[3],fill="#a9bbcf")
            writer.send(canvas.tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--after",default=str(oj.BUNDLED/"iteration1100.npz"))
    ap.add_argument("--before",default=str(oj.BUNDLED/"iteration100.npz"))
    ap.add_argument("--motion",default=str(oj.REFERENCE))
    ap.add_argument("--name",default="comparison")
    ap.add_argument("--metrics-only",action="store_true")
    args = ap.parse_args()
    env = oj.DanceEnv(129,auto_reset=False,max_seconds=60,motion=args.motion)
    runs = [test(env,p) for p in (args.before,args.after)]
    assert np.array_equal(runs[0][2],runs[1][2])
    (oj.OUT/(args.name+".json")).write_text(json.dumps([r[0] for r in runs],indent=2))
    if not args.metrics_only:
        render(env,runs,oj.OUT/(args.name+".mp4"))
