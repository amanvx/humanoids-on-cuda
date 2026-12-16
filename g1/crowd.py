"""Render the final policy in 1,024 independent Newton worlds."""
from types import SimpleNamespace
import math
import numpy as np
from PIL import ImageFont, ImageDraw
import imageio_ffmpeg as ff
import orange_justice as oj

args = SimpleNamespace(robots=1024,spacing=1.8,seconds=6.3,fps=25,
                       policy=str(oj.BUNDLED/"iteration1100.npz"), motion=str(oj.REFERENCE))
env, frames, ms, falls, iteration = oj.rollout(args)
assert iteration == 1100
w,h = 1280,720
renderer = oj.Hm.Renderer(oj._Layout(args.robots, args.spacing, env.visual), w, h, ss=1)
half = .5*(env.grid-1)*args.spacing
ids = np.arange(args.robots)
homes = np.stack([ids%env.grid, ids//env.grid],1)*args.spacing-half
title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf",25)
small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",17)
writer = ff.write_frames(str(oj.OUT/"crowd1100.mp4"),(w,h),fps=args.fps,quality=9)
writer.send(None)
try:
    for i, poses in enumerate(frames):
        assert np.isfinite(poses).all()
        local = poses.reshape(args.robots,oj.NB,7).copy()
        local[:,:,:2] -= homes[:,None,:]
        t = i/args.fps
        u = min(1,max(0,(t-1.6)/4.45))
        u = u*u*(3.-2.*u)
        # Ease away from one robot in the front row to show the whole grid.
        dist = 2.65 * (106/2.65)**u
        angle = -.36 + .14*t
        elevation = .135 + .54*u
        target = np.array([half*(1-u**3), -.9*(1-u), .75])
        eye = target + dist*np.array([math.cos(angle)*math.cos(elevation),
                                     math.sin(angle)*math.cos(elevation),math.sin(elevation)])
        frame = renderer(local.reshape(-1,7), eye, target, fov=40).convert("RGB")
        draw = ImageDraw.Draw(frame, "RGBA")
        draw.rectangle((0,0,w,61),fill=(10,16,25,220))
        draw.rectangle((0,h-39,w,h),fill=(10,16,25,220))
        draw.text((25,12),"Orange Justice",font=title,fill="#ffac65")
        draw.text((239,19),"1,024 Unitree G1 robots    /    Newton XPBD    /    RTX 3050",font=small,fill="white")
        draw.text((w-25,18),f"PPO    •    Iteration {iteration:,}",anchor="ra",font=small,fill="#75ebca")
        draw.text((25,h-32),"Orange justice by Coldary   /   CC BY 4.0   /   Retargeted to G1",font=small,fill="#dee6f1")
        draw.text((w-25,h-32),f"Policy playback    /    {t:.2f} s",anchor="ra",font=small,fill="white")
        writer.send(frame.tobytes())
        if i%40 == 0:
            print(f"Rendered {i+1} of {len(frames)} frames", flush=True)
finally:
    writer.close()
