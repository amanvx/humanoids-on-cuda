"""Render the retargeted animation directly, without a trained policy."""
import imageio_ffmpeg as ff
import numpy as np
from PIL import ImageDraw, ImageFont
import orange_justice as oj


def main():
    robot, visuals = oj.g1_free()
    motion = oj.load_motion()
    ref = oj.build_reference(robot, motion)
    model = robot.finalize(device='cpu')
    draw_robot = oj.Hm.Renderer(oj._Layout(1, 1.7, visuals), 960, 720, ss=1)
    writer = ff.write_frames(str(oj.OUT/'reference.mp4'), (960, 720), pix_fmt_in='gray',
                             fps=oj.NREF/motion['period'], quality=8)
    writer.send(None)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 18)
    try:
        for i in range(oj.NREF):
            q = np.concatenate((ref['root'][i], ref['q'][i])).astype(np.float32)
            _, bodies = oj._sole_height(robot, model, q)
            frame = draw_robot(bodies, (2.95, .6, 1.02), (0., 0., .76), fov=36)
            draw = ImageDraw.Draw(frame)
            draw.text((24, 18), "UNITREE G1    /    REFERENCE MOTION", font=font, fill=245)
            draw.text((24, 674), "Orange justice by Coldary   /   CC BY 4.0   /   Retargeted to G1", font=font, fill=245)
            writer.send(frame.tobytes())
    finally:
        writer.close()


if __name__ == '__main__':
    main()
