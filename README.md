# 🎱 Indy7 Billiard System

**UNIST · Introduction to Robotics (MEN471) · Team 2**

**Keywords** · 6-DoF manipulation · Calibration and transformations · Inverse kinematics · Trajectory planning · ArUco · OpenCV · MuJoCo

## 📸 Project Gallery

<table>
  <thead>
    <tr>
      <th align="center" width="320">Shot Planning GUI</th>
      <th align="center" width="320">MuJoCo Simulation</th>
      <th align="center" width="320">Hardware Strike</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><a href="docs/media/shot-planning.gif"><img src="docs/media/shot-planning.gif" alt="Integrated GUI showing the cue ball pulled back to aim the 5-ball at the bottom-right pocket" width="320"></a></td>
      <td align="center" colspan="2"><img src="docs/media/indy7-synced-strike.gif" alt="Synchronized overhead comparison of the MuJoCo simulation and Indy7 hardware sinking the orange 5-ball" width="640"></td>
    </tr>
    <tr>
      <td align="center"><a href="docs/media/shot-planning.png">Open GUI still frame</a></td>
      <td align="center"><a href="docs/media/mujoco-contacts.gif">Open simulation GIF</a></td>
      <td align="center"><a href="docs/media/indy7-corner-pocket.gif">Open hardware GIF</a></td>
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

```mermaid
---
config:
  theme: base
  themeVariables:
    background: '#ffffff'
    lineColor: '#52645e'
    edgeLabelBackground: '#ffffff'
    primaryTextColor: '#18342c'
    fontFamily: 'system-ui, sans-serif'
  flowchart:
    nodeSpacing: 25
    rankSpacing: 37
---
flowchart LR
    C("Overhead camera<br/>ArUco-marked table") -->|Frames| V("Vision tracker<br/>OpenCV + ArUco")
    V -->|Ball positions| G("Shot GUI<br/>PySide6")
    G <-->|Shot and status| W("Robot worker<br/>IK + trajectory checks")
    W <-->|IndyDCP| I("Indy7 arm<br/>Robot controller")
    P[("Table calibration<br/>NPZ")] --> W
    W --> M("MuJoCo preview")
    W --> L[("Run logs")]

    classDef hardware fill:#fff3df,stroke:#be8b42,color:#482d0f,stroke-width:1.5px;
    classDef software fill:#eaf6ef,stroke:#4c8a72,color:#173b2f,stroke-width:1.5px;
    classDef data fill:#eff3f8,stroke:#7f91aa,color:#253954,stroke-width:1.5px;
    class C,I hardware;
    class V,G,W,M software;
    class P,L data;
```

Amber denotes hardware, green denotes software, and blue denotes stored data.

### Shot Sequence Diagram

```mermaid
---
config:
  theme: base
  themeVariables:
    actorBkg: '#eaf6ef'
    actorBorder: '#4c8a72'
    actorTextColor: '#173b2f'
    actorLineColor: '#86a397'
    signalColor: '#364e44'
    signalTextColor: '#233c32'
    noteBkgColor: '#fff3df'
    noteBorderColor: '#be8b42'
    noteTextColor: '#482d0f'
    labelBoxBkgColor: '#eff3f8'
    labelBoxBorderColor: '#7f91aa'
    labelTextColor: '#253954'
    loopTextColor: '#253954'
    fontFamily: 'system-ui, sans-serif'
  sequence:
    mirrorActors: false
    useMaxWidth: true
    actorMargin: 38
    messageMargin: 27
    width: 128
---
sequenceDiagram
    actor O as Operator
    participant G as GUI
    participant W as Robot worker
    participant M as MuJoCo
    participant I as Indy7

    Note over G,W: Camera tracking supplies the table state
    O->>G: Aim and set power
    G->>W: Submit shot and ball positions
    W->>W: Check approach, strike, and return
    W-->>G: Report passing routes
    opt Preview a passing combination
        O->>G: Select route and preview
        G->>W: Request preview
        W->>M: Replay the checked trajectory
    end
    opt Hardware mode
        O->>G: Prepare the shot
        G->>W: Request preparation
        W->>I: Move to stroke start
        I-->>W: Report measured pose
        W->>W: Recheck strike and return
        W-->>G: Ready for final approval
        O->>G: Approve the strike
        G->>W: Send final approval
        W->>I: Strike and return to waiting pose
        W-->>G: Report completion
    end
```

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

The integrated GUI needs a Python 3.10 robot worker, the Indy7 runtime and model, and a table calibration file (`.npz`). The runtime lives in `robot/runtime/` in a packaged release, or in the parent project's `src/` and Indy7 model folders in the full project layout.

```powershell
conda create -n indy7-230 python=3.10 -y
conda activate indy7-230
python -m pip install -r .\robot\requirements.txt
$robotPython = (Get-Command python).Source
$points = (Get-ChildItem .\calibration\table_calib_points_*.npz | Sort-Object Name -Descending | Select-Object -First 1).FullName
uv run --no-project --python 3.14 --with-requirements requirements.txt python -B .\run_with_robot.py --robot-python $robotPython --points $points
```

Run the commands in the same Conda-activated PowerShell. In the GUI, submit a shot with **Enter**, select a passing route and avoidance mode, and open **MuJoCo Preview**.

The preview replays the checked arm motion and simulates contact between the tip, balls, and table. The route check evaluates TCP tracking, joint limits, and singularity margins separately.

### Operate the robot

Configure the IndyDCP client, controller IP, tool TCP, camera, and table calibration before adding `--real` to the launch command. Hardware mode requests a move to the waiting pose at startup. After the robot reaches the preparation pose, use the final approval control to execute the stroke.

| Guide | Covers |
| --- | --- |
| [Setup and reproduction](docs/setup.html) | Python environments, hardware, camera calibration, and table teaching |
| [GUI operation](docs/operation.html) | Aiming, route review, final approval, recording, and logs |

The guides are in Korean and can be opened locally in a browser. The synthetic calibration walkthrough uses `examples/table_demo.npz` from the packaged release.

## 📁 Repository Layout

| Path | Purpose |
| --- | --- |
| `docs/` | Setup and operation guides, screenshots, and GIFs |
| `vision/` | Camera input, ArUco detection, ball tracking, and video capture |
| `gui/` | Table view, shot planning, and sample ball layouts |
| `robot/` | Trajectory checks, MuJoCo preview, real robot control, and telemetry |
| `calibration/` | Sample settings and local table calibration |
| `logs/` | Recorded shots, camera footage, joint data, and TCP traces |
| `run.py` / `run_with_robot.py` | Basic GUI / integrated robot GUI |
| `calibration.py` | Robot-to-table teaching workflow |

The Indy7 model comes from Neuromeka's `indy_description`. Its `assets/indy7/package.xml` records the source and BSD license.
