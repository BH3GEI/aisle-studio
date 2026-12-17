# Codex → Nano → Nexus → Studio: three cubes

Codex operates the simulated Nano through JSON commands, reads measured state
and camera images, and places three cubes from low pickup pedestals onto a
coffee table. DoRobot Studio displays the running physics through its external
live-stream socket. The left arm performs all three pickups; the right arm
remains parked.

## Collision safety and scene geometry

- **Grounded wheels and visibility:** the planar base places `base_link` at
  `base_z = 0.0343 m` (wheel joint height `+0.01671 m` minus the `0.051 m`
  wheel radius), so the wheels touch the floor instead of hovering 50 mm above
  it. Wheel visuals use the brighter `wheel_rubber` material
  `(0.22, 0.23, 0.25, 1)`. The overview camera uses a 23.6° elevation (≤ 25°)
  so the grounded wheels and their contact shadows remain visible. Because the
  planar translation joints provide transport rather than wheel traction, the
  grounded wheels roll passively (`kp = 0`) instead of fighting the floor with
  stiff wheel position drives.
- **Geometric anti-self-collision limits (几何防自碰撞限位，待 Nano 实机标定):**
  `model.apply_geometric_safe_limits` clamps the arm and head-pan limits inside
  this demo (`Kinematics` and the generated `nano-planar.urdf`) to exclude the
  large self-collision region—including chassis intrusion near `J2 = +1.83 rad`
  and wrist fold-back above `J3 = +1.35 rad`—while keeping the shared
  `data/adora_nano/adora_nano.urdf` limits untouched for AISLE Studio's
  ground-grasp, tall-table, push-IK, and stow routines. These bounds are a
  geometric safety envelope, not a hardware calibration. Arm/head/wheel
  actuator efforts are clamped to the URDF limit of `1.86 N·m` (`1.0 N·m` for
  the gripper).
- **Runtime anti-penetration checks (`collision.py`):** before any joint or
  Cartesian motion executes, every interpolated waypoint is checked against
  non-adjacent convex collision hulls (clearance ≥ 5 mm, excluding the
  shoulder bracket's inherent CAD hull overlap and directly joint-connected
  links) and against the tabletop footprint (lowest arm/finger point inside the
  table projection ≥ tabletop + 15 mm). The native Rust backend keeps
  `UrdfMultibodyOptions::DISABLE_SELF_CONTACTS` because of that inherent
  non-adjacent shoulder CAD overlap, relying on planner/clearance gates instead.
- **Scene dimensions:** the coffee table top is at `0.30 m`, and the three
  pickup cubes start on `0.20 m` pedestals (cube centres at `0.22 m`), above
  the ~`0.16 m` vertical-grasp floor of the bounded arm. Navigation inflates
  furniture and pedestal footprints by a `0.340 m` chassis radius; carrying
  routes use a north bypass and a central corridor (`x = -0.34 m`) with
  side/front table stand-offs of at least `0.33 m` / `0.38 m`.

## Exact model and Studio version

This demo uses Studio development branch `feat/nano-rust-runtime`, commit
`c76b6c5a8966235feed76dd95d4363ec6954c7bf`, checked against GitHub on 2026-11-16.
It is newer than `main` (`f218095`) and release `v0.1.0-rc.2` (`f73ea08`).
Local demo changes are on `demo/nano-three-cubes`.

The loaded model is [`data/adora_nano/adora_nano.urdf`](../../data/adora_nano/adora_nano.urdf),
SHA-256 `e2eb205ccee0b56ff93c23dcfa91cd8e7b2b04c9c01fff4362ead77c3c537f1c`.
Nexus renders its **28 visual STL meshes with the URDF materials**, separately
from its collision shapes. Studio renders the same source model.

This is the repository's Nano model, including its extended arms, not a
substituted SO-100 model. Its [provenance](../../data/adora_nano/provenance.json)
explicitly identifies the mirrored left-arm simulation override as **not a
hardware-validated assembly**. Camera optics and inertias are nominal.

Each run generates a derivative URDF adding two planar translation joints for
the base. Original model assets remain unchanged. This provides consistent
transport velocity in Nexus; it is not a wheel-traction or physical-control
validation. The arm and all three cubes use contact physics: no cube pose
writes, attachment, weld, or scripted object transport.

## Run and watch live

Tested on macOS Apple Silicon with Metal, Python 3.13.5, and sibling AISLE
checkout `../AISLE` at `845e31f5d1871905e69c9d838f90a32c62bd6476`.
AISLE itself is not modified by this demo.

Build Studio once from the repository root. Raw live textures do not require
the optional FFmpeg playback feature:

```sh
cargo build --locked -p dorobot-flex --bin dorobot-flex --no-default-features
```

In terminal 1, open Studio. It reconnects when the source becomes available:

```sh
target/debug/dorobot-flex --live-socket /tmp/nano-three-demo.sock --screen live
```

In terminal 2, execute the saved command plan in a **fresh** output directory:

```sh
uv run --project ../AISLE --frozen --python 3.13.5 \
  --with 'dimforge-nexus3d==0.2.1' \
  --with 'opencv-python-headless==5.0.0.93' \
  --with 'scipy==1.18.1' \
  python -u tools/nano-three-cubes/demo.py \
  --socket /tmp/nano-three-demo.sock \
  --output tools/nano-three-cubes/runs/my-run-001 \
  --plan tools/nano-three-cubes/plan.json

uv run --project ../AISLE --frozen --python 3.13.5 \
  python tools/nano-three-cubes/verify.py tools/nano-three-cubes/runs/my-run-001
```

The plan replays Codex's saved commands; it does not invoke a new Codex agent.
Omit `--plan` for interactive operation, supplying one JSON object per line:

```json
{"op":"select","cube":"red"}
{"op":"navigate","position":[-0.91,-0.73]}
{"op":"snapshot","name":"inspect"}
{"op":"finish"}
```

The command log records accepted and rejected commands with observations.
Navigation checks furniture, room bounds, and unlifted cubes before moving.
Codex supplies waypoints and IK targets using known scene geometry and measured
simulator poses. This is not visual SLAM or a general collision-free arm planner.
Nominal arm motors can contact the table during lowering; verification judges
the released objects, not an assumed success when commands finish.

## What Studio shows

- A movable 3D room view with Nano, furniture, and all three measured cube poses.
- Three synchronized, link-mounted cameras: head, left wrist, right wrist.
- Seventeen measured joint channels and their targets on the physics clock.
- Connection state, actual preview rate, stale-frame indication, and completion.

Use the 3D panel's maximize button, **View: Follow**, or drag/scroll to inspect
the task. The local UI fix makes `--live-socket` select an external-stream
layout, exposes reconnect/disconnect, and hides unrelated gamepad instructions.
Built-in controller sessions retain their separate layout.

Preview is sampled at **5 Hz of simulation time**, with a bounded latest-frame
transport. Rendering may run faster or slower than real time. Physics pauses
while waiting for an interactive command or computing an IK path; Studio then
honestly shows the last frame as stale. It resumes when new samples arrive.
The source is an external Python AISLE/Nexus process; Studio remains the latest
native Rust application. The built-in Rust gamepad simulator is not the source
for this Codex-controlled run.

## Evidence and limits

`verify.py` independently checks all three cubes: start on a low pedestal,
true lift of at least 100 mm above the pedestal support surface (and above the
table), transport horizontally with the gripper, placement inside table edges
at tabletop height, two seconds of independent rest after hand withdrawal, and
open gripper. A cube left stationary on its pedestal cannot satisfy these
checks. It also checks joint limits, the 1.86 N·m effort bound, grounded wheel
height, ≥ 5 mm non-adjacent link clearance, ≥ 15 mm tabletop clearance,
finite states, and the sample clock; `test_clearance.py` includes a legacy
folded/table-penetrating stationary trajectory as a negative control that must
be rejected.

Run the clearance and model regression tests from `tools/nano-three-cubes`:

```sh
python3 -m unittest -v test_clearance.py
```

Runs contain `demo.mp4` (overview plus external grasp close-up), `commands.jsonl`,
`trajectory.json`, `verification.json`, model/source hashes in `manifest.json`,
and atomic `live.png` / `live.json`. `stream.json` records published frames and
connected clients. `observe_studio.py` can save the app's opt-in read-only
`DOROBOT_UX_REPORT` telemetry to independently confirm displayed samples.

The overview video is 20 fps in simulation time; it is distinct from Studio's
three live camera textures. This demo records video and measured JSON evidence,
not a finalized LeRobot episode. Studio's native Record/Save workflow and
physical Nano validation are separate.

## Completed plan replay

Local evidence is in `runs/pr10-verified/` (generated files are Git-ignored).
All **40 global and per-cube checks** passed over **283.6 seconds** and
**5,672 measured samples**. Final red/green/blue cube centres were
`[0.5284, 0.1894, 0.3200]`, `[0.6379, 0.1746, 0.3200]`, and
`[0.3988, 0.1703, 0.3200]` metres. Peak lifts above the pedestal support
surface were `196.1`, `197.4`, and `205.9 mm`; carry-phase horizontal
displacements were `0.620`, `0.759`, and `0.540 m`.

The measured minimum non-adjacent link clearance was **10.65 mm**, and the
minimum arm/finger clearance inside the table footprint was **+21.63 mm**.
The wheel bottom was `+0.01 mm` relative to the floor and the maximum joint
limit excess was zero. `verification.json` reports `ok: true` and
`hardware_tested: false`.

`plan.json` contains **58 commands**, ending with the hand withdrawn and the
blue cube settled for two seconds. Every saved-plan command matches the
successful prefix in `commands.jsonl`. The log additionally records an
experimental parking interpolation rejected by the clearance gate after the
task was complete; it advanced no physics and is not part of the saved plan.

Studio build, six live-protocol tests, four panel-layout tests, five Nano model
symmetry tests, and Python lint checks passed. To collect UI evidence on another
run, launch Studio with `DOROBOT_UX_REPORT=/tmp/nano-studio-report.json`, then run:

```sh
python3 tools/nano-three-cubes/observe_studio.py \
  --report /tmp/nano-studio-report.json --run tools/nano-three-cubes/runs/my-run-001

uv run --project ../AISLE --frozen --python 3.13.5 \
  python tools/nano-three-cubes/verify_studio.py tools/nano-three-cubes/runs/my-run-001
```

Start the observer while the source is running; run the verifier after completion.
