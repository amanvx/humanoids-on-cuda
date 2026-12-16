"""Generate a procedural test loop independent of the optional Sketchfab animation."""
from pathlib import Path
import numpy as np

phase = np.arange(120) * (2*np.pi/120)
sway = np.sin(phase)
beat = np.cos(2*phase)
q = np.zeros((120, 29), dtype=np.float32)
bend = .22 + .09*beat
for leg, arm, sign in [(0,15,1), (6,22,-1)]:
    q[:,leg:leg+6] = np.stack([-bend, .06*sway, .04*sign*beat, 2*bend, -bend, -.06*sway], 1)
    q[:,arm:arm+4] = np.stack([-.5+.48*beat-sign*.25*sway,
                                sign*(.5+.76*beat)+.32*sway, -.35*sign*sway,
                                .36-.6*np.sin(2*phase)], 1)
q[:,12] = .23*sway
q[:,13] = -.12*sway
out = Path(__file__).parent / "out"
out.mkdir(exist_ok=True)
np.savez(out/"sample.npz", q=q, root_rot=np.tile([0., 0., 0., 1.], (120, 1)), fps=60.)
