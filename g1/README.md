# Experiment guide

Run these commands from the project root after [setup](../README.md#try-it-on-windows). The viewer and trainer both use the GPU. Close the viewer during training if throughput drops.

## Replay the published policies

The [checkpoints](../checkpoints/) directory contains inference weights and observation statistics for five iterations. These NumPy files contain numeric arrays only. They omit the optimizer state. The reference file holds 189 poses sampled at 30 Hz, including pelvis orientation and 29 joint angles.

```powershell
.\dance.ps1 preview
.\.venv\Scripts\python.exe g1\compare.py --after checkpoints\iteration750.npz --name eval750
.\.venv\Scripts\python.exe g1\crowd.py
```

- **Preview** produces a pose sheet using forward kinematics. It shows the reference before physics.
- **Compare** runs two controllers on matched phases. The command above compares iteration 100 with 750. Add `--metrics-only` for JSON without video. The first robot starts at phase zero. The remaining 128 begin at pseudorandom phases using the same seed for both policies. The script checks that the two sets of phases match.
- **Crowd** runs 1,024 separate Newton worlds from one common phase using checkpoint 1,100. It renders `g1/out/crowd1100.mp4`.

The published [results](../docs/results.json) come from the original laptop runs. GPU contact simulation can vary slightly between runs. All robot instances share network parameters. Each instance has its own simulated state, observations and actions.

## Train a new policy

The bundled motion works without downloading the original animation. A small first run is useful for checking the setup.

```powershell
.\dance.ps1 train -Worlds 128 -Iterations 25
.\dance.ps1 train -Resume -Worlds 128 -Iterations 75
```

For the configuration used in the demo, start with a clean output folder and run the following **instead** of the small run.

```powershell
.\dance.ps1 train -Worlds 1024 -Iterations 100
.\dance.ps1 train -Resume -Worlds 1024 -Iterations 1000
```

Open another terminal and run `.\.venv\Scripts\python.exe monitor.py` for live metrics. Each iteration collects 24 control steps per world. At 1,024 worlds that gives 24,576 samples per update. The final 1,000 updates took about 11.6 minutes on the test laptop with compiled kernels. Runtime depends on hardware, thermals and other GPU work.

The trainer saves `g1/out/oj_policy.pt` every 25 iterations and at the end. It also saves before stopping on a sustained throughput drop. The PowerShell wrapper guards against replacing a local checkpoint. Use `-Resume` to add iterations to that local run. Archive your existing output directory before starting an unrelated experiment.

**Playback selection.** The viewer and `play` prefer a local training checkpoint when available. Otherwise they use the bundled final policy and its matching reference. Restart the viewer after switching between the bundled and local runs. To force a bundled replay, run

```powershell
.\.venv\Scripts\python.exe g1\orange_justice.py play --policy checkpoints\iteration1100.npz --motion checkpoints\oj_motion.npz --robots 16 --seconds 6.3 --draft
```

## Use another motion

Start with a fresh output folder. Choose a compatible animated GLB that you have permission to use.

```powershell
.\dance.ps1 prepare -MotionFile "C:\Motions\dance.glb"
.\dance.ps1 preview
```

Inspect `g1/out/oj_reference.png` before training. The new `oj_motion.npz` in that directory takes priority for training. Keep a trained policy with the reference used to train it. The optional video input in `video_to_motion.py` needs OpenCV and MediaPipe, which are outside the tested GLB setup.

## Rebuild the cinematic demo

These scripts use the bundled checkpoints, Windows fonts, OpenGL and FFmpeg through imageio-ffmpeg. Run them in order. The edit and score are timed to the supplied 6.3-second routine.

```powershell
.\.venv\Scripts\python.exe g1\film_capture.py
.\.venv\Scripts\python.exe g1\film.py
.\.venv\Scripts\python.exe g1\film_audio.py
.\.venv\Scripts\python.exe g1\film_export.py
```

Capture stores body transforms under `g1/out/film/` and verifies that the synchronized replay finished without a failure. Export creates a high-quality master in `g1/out/`. The [README demo](../media/demo.mp4) is a smaller H.264 encode of that master.

## Troubleshooting

- **First launch appears idle.** Run the viewer from PowerShell to see kernel compilation. The double-click launcher writes to `g1/out/viewer.log`.
- **No CUDA device.** Check `nvidia-smi` and re-run setup in the project environment. The simulator requires an NVIDIA GPU. The OpenGL renderer can run on integrated graphics.
- **Low frame rate.** Show fewer robots or reduce the window size. This reduces drawing cost. To reduce the number of physics worlds, use `play -Robots 4` through the PowerShell wrapper.
- **Wrong folder or no output.** Start in the repository root and use the project Python executable shown above. The optional monitor reads the default training log.
