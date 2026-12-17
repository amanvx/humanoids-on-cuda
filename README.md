# Humanoids on CUDA

![README views](https://komarev.com/ghpvc/?username=amanvx-humanoids-on-cuda&label=README+views&color=0078d4&style=flat-square)

**One policy, 1,024 simulated Unitree G1 robots, and a 6.3-second dance loop on an RTX 3050 laptop.**

<p align="center">
  <a href="./media/demo.mp4">
    <img src="./media/preview.gif" width="800" alt="A dancing Unitree G1 and the full formation of 1,024 simulated robots. Click to watch the 40-second demo.">
  </a>
</p>

[**Watch the 40-second demo**](media/demo.mp4) · [Evaluation data](docs/results.json) · [Training and rendering guide](g1/README.md) · [Credits](CREDITS.md)

At iteration 100, the robot fell after 1.02 seconds. At iteration 1,100, it finished the routine. The demo replays saved checkpoints from the same starting pose, then pulls back to show all 1,024 robots running the learned controller in parallel.

This Windows adaptation of [Matthew Hamilton’s Orange Justice demo](https://github.com/matthewhamilton3141/warp-on-metal/tree/afdd841faf9df35567649b57c58cad5c296c4ade/demo) runs Newton and Warp directly on NVIDIA CUDA. It adds an interactive OpenGL viewer, a training monitor, matched checkpoint evaluations, and a cinematic renderer. Five inference checkpoints and the retargeted motion are included.

## Try it on Windows

The tested machine ran Windows 11 with a GeForce RTX 3050 Laptop GPU (6 GB VRAM) and 16 GB RAM. Install [Git](https://git-scm.com/downloads/win), [uv](https://docs.astral.sh/uv/getting-started/installation/), and an NVIDIA driver compatible with CUDA 12.8. Use a short checkout path if Windows has long-path restrictions.

From PowerShell in the repository root, run

```powershell
.\dance.ps1 setup
.\.venv\Scripts\python.exe g1\viewer.py
```

Setup creates a Python 3.12 environment and installs CUDA-enabled PyTorch. The first launch downloads the G1 model through Newton and compiles GPU kernels. Allow several minutes. After setup you can also double-click **Open Viewer.cmd**.

| Action | Control |
| --- | --- |
| Orbit, pan, zoom | Left drag, right drag, scroll |
| Pause or restart the loop | Space or R |
| Close-up or full formation | C or F |
| Show 1, 4, 9, 16, 64, 256 or 1,024 robots | Keys 1–7 |
| Change playback speed | Left and right arrows |
| Exit | Esc |

The viewer starts with nine visible robots. Press **7** to see all 1,024. The visibility setting changes rendering cost while all simulation worlds continue running. The viewer resets at the end of each loop. The evaluation below disables resets.

## What the controller learns

The reference animation supplies the rhythm and target pose. Every 20 milliseconds, a shared neural network observes each robot’s state and dance phase, then predicts corrections to its 29 joint targets. Newton simulates gravity, contact and joint drives. Proximal policy optimization (PPO) rewards the robot for following the motion while keeping its balance.

The learner uses reference targets during playback. The motion file and policy weights work together.

## Results

Each checkpoint faced the same 128 random starting phases and one separate trial from the first pose. A trial ended if the robot fell, tilted too far or drifted more than 0.6 m from its spot. Time is capped at one loop.

| PPO iteration | From first pose | Mean over random starts | Full loops |
| ---: | ---: | ---: | ---: |
| 100 | 1.02 s | 1.04 s | 0 / 128 |
| 250 | 1.58 s | 1.40 s | 0 / 128 |
| 500 | 3.24 s | 2.37 s | 0 / 128 |
| 750 | 5.38 s | 5.16 s | 83 / 128 |
| **1,100** | **6.30 s** | **6.22 s** | **126 / 128** |

The final policy completed **98.4%** of the random-start trials. In a separate synchronized replay, all 1,024 simulated robots finished from the same opening pose. That crowd shot demonstrates scale. The random-start trials measure stability across different phases. Neither test scores artistic accuracy or establishes performance on physical hardware.

[![Training reward and episode duration across 1,100 iterations, followed by checkpoint results](media/progress.svg)](docs/results.json)

## Reproduce the comparison

```powershell
.\.venv\Scripts\python.exe g1\compare.py --metrics-only
.\dance.ps1 play -Robots 16 -Seconds 7
```

The first command evaluates bundled iterations 100 and 1,100. Omit `--metrics-only` to render a side-by-side MP4. The second command renders a smaller crowd. Outputs go to `g1/out/`. See the [experiment guide](g1/README.md) for training, custom motion, checkpoint selection and the full film pipeline.

## Credits and licensing

Windows adaptation, training and demo production by **Aman Vishwakarma**. The original G1 trainer, motion retargeting and ray tracer are adapted from [Matthew Hamilton’s warp-on-metal](https://github.com/matthewhamilton3141/warp-on-metal). The dance uses [Orange justice by Coldary](https://sketchfab.com/3d-models/orange-justice-31b3596641af4e238c1491c450cc6df5), retargeted to the G1 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The code is distributed under [Apache 2.0](LICENSE). See [credits and asset terms](CREDITS.md) for the robot model, motion data, and media.
