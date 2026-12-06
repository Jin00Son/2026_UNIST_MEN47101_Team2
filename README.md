# 🎱 Indy7 Billiard System

**UNIST · Introduction to Robotics (MEN471) · Team 2**

**Keywords** · 6-DoF manipulation · Calibration and transformations · Inverse kinematics · Trajectory planning · ArUco · OpenCV · MuJoCo

## 📸 Project Gallery

<table>
  <tbody>
    <tr>
      <th align="center" colspan="2">Shot Planning GUI</th>
    </tr>
    <tr>
      <td align="center" colspan="2"><a href="docs/media/shot-planning.gif"><img src="docs/media/shot-planning.gif" alt="Integrated GUI showing the cue ball pulled back to aim the 5-ball at the bottom-right pocket" width="320"></a></td>
    </tr>
    <tr>
      <th align="center" width="320">MuJoCo Simulation</th>
      <th align="center" width="320">Hardware Strike</th>
    </tr>
    <tr>
      <td align="center" colspan="2"><img src="docs/media/indy7-synced-strike.gif" alt="Synchronized overhead comparison of the MuJoCo simulation and Indy7 hardware sinking the orange 5-ball" width="640"></td>
    </tr>
  </tbody>
</table>

All three panels show the same shot. The integrated GUI shows the pull-back gesture used to set the aim and stroke level. The MuJoCo and hardware animation aligns the strike, the 5-ball dropping into the bottom-right pocket, and the arm's return. The replay uses the recorded ball layout and stroke settings, with the cloth's rolling resistance fitted to the cue ball's observed stopping position.

## 🤖 Project Overview

We built a camera-guided billiards system around a Neuromeka Indy7. An overhead camera tracks the balls on a miniature table, and the operator chooses the shot direction and power in the GUI. The system checks the approach, strike, and return trajectories before the operator can approve the shot on the robot.

### Robotics and Vision

**Robotics**

- **Calibration and coordinate transformations** use four taught points in marker order **2 → 0 → 1 → 3** to estimate the rotation and translation from the table frame to the robot base frame. The planner uses this transform to express ball positions and shot directions in robot base coordinates.
- **Trajectory planning and inverse kinematics** turn the chosen direction and impact speed into joint motion for the approach, strike, and return. MuJoCo checks tool-tip tracking, joint limits, and Jacobian-based singularity margins.

**Computer vision**

- **ArUco pose estimation** uses four markers and OpenCV's `solvePnP` to locate the table and rectify the image at ball-center height. Marker 2 is the origin, with +X toward marker 3 and +Y toward marker 0.
- **Ball detection and identification** use the Hough circle transform to find ball centers and HSV color and stripe features to identify them. The Hungarian algorithm assigns unique ball labels across the visible set.

### Hardware–Software Architecture

![Hardware–software architecture](docs/media/system-architecture.svg)

Amber denotes hardware, green denotes software, and blue denotes stored data.

### Shot Sequence Diagram

![Shot sequence from aiming to robot return](docs/media/shot-sequence.png)

## 👥 Team

| Cohort | Team member | Major |
| :---: | --- | :---: |
| 22 | Noh Young-jin (노영진) | ME |
| 22 | Ahn Hyeong-jun (안형준) | ME |
| 22 | Son Jin-woo (손진우) | ME |
| 22 | Choi Min-jun (최민준) | ME |
| 23 | Kim Young-hyun (김영현) | ME |
| 23 | Lee Ye-na (이예나) | ME |
| 24 | Lee Seo-yeon (이서연) | ME |
| 24 | Jeong Min-taek (정민택) | ME |

## 🛠️ Setup and Guide

### Launch the GUI

From the project folder in Windows PowerShell, use `uv` to start the Python 3.14 GUI. The sample ball layout supports aiming and stroke-level selection without a camera or robot.

```powershell
uv run --no-project --python 3.14 --with-requirements requirements.txt python -B .\run.py
```

### Run the MuJoCo preview

The integrated GUI uses the Python 3.10 robot worker in `robot/runtime/` and loads the Indy7, cue tip, and table models from `assets/`. The command below opens the included synthetic calibration and example ball layout.

```powershell
conda create -n indy7-230 python=3.10 -y
conda activate indy7-230
python -m pip install -r .\robot\requirements.txt
$robotPython = (Get-Command python).Source
uv run --no-project --python 3.14 --with-requirements requirements.txt python -B .\run_with_robot.py --robot-python $robotPython --points .\examples\table_demo.npz --state .\examples\table_demo.json --demo-shot 0 1
```

Run the commands in the same Conda-activated PowerShell. Pass the Python executable from that environment using `--robot-python`. In the GUI, submit a shot with **Enter**, select a passing route and avoidance mode, and open **MuJoCo Preview**.

The preview replays the checked arm motion and simulates contact between the tip, balls, and table. The route check evaluates TCP tracking, joint limits, and singularity margins separately.

### Operate the robot

Configure the IndyDCP client, controller IP, tool TCP, and camera, then launch with a measured table calibration and `--real`. Use the hardware launch command in the setup guide. Hardware mode requests a move to the waiting pose at startup. After the robot reaches the preparation pose, use the final approval control to execute the stroke.

| Guide | Covers |
| --- | --- |
| [Setup and reproduction](docs/setup.html) | Python environments, hardware, camera calibration, and table teaching |
| [GUI operation](docs/operation.html) | Aiming, route review, final approval, recording, and logs |

The guides are in Korean and can be opened locally in a browser.

### Auto-aim (optional)

Press **A** in either GUI to aim at the easiest pot, and **N** to step through the other candidates. The choice is plain geometry in `gui/shot_select.py`, so it needs no account, key, or network. It only sets the aim: sending the shot and approving robot motion stay manual. Nothing is chosen while a ball is moving or undetected.

```powershell
python .\auto_shot.py --state .\gui\sample_tracker.txt      # same selection without a window
```

A language model can optionally pick among the computed candidates from a spoken-style request such as "the green ball". Start the GUI or `auto_shot.py` with `--llm <backend>`; without that flag no model is ever called.

| Backend | Credential, supplied by each person on their own computer |
| --- | --- |
| `claude-cli` | That person's own Claude Code login (`claude`, then `/login`) |
| `anthropic` | `ANTHROPIC_API_KEY` environment variable |
| `gemini` / `groq` / `openrouter` | `GEMINI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` environment variable |
| `ollama` | None. The model runs locally |

How it attaches to the existing flow is drawn in [docs/auto-aim.html](docs/auto-aim.html) (Korean). It is a side experiment with language models, not a core part of the system.

The repository holds no credentials and reads none from files. Do not commit keys or share one person's login or key with the team: on a shared computer, run without `--llm` or sign out with `/logout` afterwards.

## 📁 Repository Layout

| Path | Purpose |
| --- | --- |
| `docs/` | Setup and operation guides, screenshots, and GIFs |
| `vision/` | Camera input, ArUco detection, ball tracking, and video capture |
| `gui/` | Table view, shot planning, and sample ball layouts |
| `robot/` | Trajectory checks, MuJoCo preview, real robot control, and telemetry |
| `assets/` | MuJoCo scene, Indy7 URDF, and tool and table meshes |
| `examples/` | Synthetic table calibration and sample ball positions |
| `calibration/` | Sample settings and local table calibration |
| `logs/` | Recorded shots, camera footage, joint data, and TCP traces |
| `run.py` / `run_with_robot.py` | Basic GUI / integrated robot GUI |
| `calibration.py` | Robot-to-table teaching workflow |

The Indy7 model comes from Neuromeka's `indy_description`. Its `assets/indy7/package.xml` records the source and BSD license.
