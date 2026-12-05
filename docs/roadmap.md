---
title: Autonomous Humanoid Project Roadmap
description: Layered architecture for an autonomous humanoid — SLAM backbone, RL navigation, generative motion, whole-body control, training pipeline, and safety supervisor.
---

# Autonomous Humanoid Project Roadmap

> **Source:** Converted from `AUTONOMOUS HUMANOID PROJECT RoadMAP.txt` (original author plan).
> This is the project's proposed architecture, not a description of implemented features.
> The original plan's technical claims and performance figures are retained as provided.

## Layer 0: The Map & Localization Backbone (Classical, Non-Negotiable)

### 1. RTAB-Map (RGB-D + IMU)

On humanoid platforms, RTAB-Map is the most practical SLAM backbone because it outputs dense
point clouds, OctoMap, and 2D occupancy grids from a single pipeline — whereas ORB-SLAM3 only
gives sparse maps.

A comparative study on the SURENA-V humanoid found ORB-SLAM3 slightly more accurate in pure
localization (ATE **0.107 vs. 0.164**), but RTAB-Map's diverse map outputs make it far more
useful for downstream navigation and manipulation.

RTAB-Map runs at **6 Hz with loop closure on a Jetson Orin (10 W mode)**, which is adequate for
onboard humanoid mapping.

### 2. Multi-LiDAR SLAM front-end (for better dynamic occlusion handling)

If you need better dynamic occlusion handling: add a multi-LiDAR SLAM front-end. A 2026 framework
for humanoids in narrow, human-centered spaces uses multi-LiDAR to reduce occlusion blind spots,
producing a global **2.5D elevation grid map** for planning.

### 3. 3D Semantic OctoMap for spatial understanding

### 4. Multi-sensor fusion (KILVO-style) for robustness

Fuse multiple sensors (KILVO-style) for robustness.

> **Output of this layer:** a local elevation/occupancy map centered on the robot, plus a global
> pose estimate.

---

## Layer 1: RL on the Map (Local Navigation & Foothold Selection)

### Option A — RL as a trajectory-tracking controller

The 2026 convenience-store deployment couples multi-LiDAR SLAM + a time-aware D* Lite global
planner + a trajectory-aware RL controller.

The RL policy takes task-oriented observations and uses tracking-error feedback, achieving:

| Metric | Result |
| --- | --- |
| Trajectory tracking MAE | **0.064 m** |
| Average replanning time | **82 ms** |
| Goal-reaching success | **100%** across 20 real trials |

### Option B — RL for perceptive locomotion from an elevation map

The **Perceptive Internal Model (PIM)** maintains an onboard, continuously updated elevation map
centered on the robot and trains an RL policy on sampled heights. This avoids the brittleness of
feeding raw depth or point clouds directly into the policy.

A more aggressive variant uses a downward-facing depth camera + U-Net to reconstruct a dense
under-base height map at control frequency, merging terrain sensing, gait regulation, and
whole-body control into a single RL policy that handles stair ascent/descent and a **46 cm gap**
on a **1.65 m, 31-DoF humanoid**.

> **Key insight:** The RL policy here is not building a map — it is **reading a map** (or a
> reconstructed elevation map) and outputting joint commands or footstep targets.

---

## Layer 2: Motionbricks

A real-time generative motion model that converts high-level commands (velocity, heading, style,
target poses) into full-body motion, i.e. poses for every joint of a humanoid.

---

## Layer 3: Whole-Body Control

Below the navigation policy, you need a whole-body controller that turns desired
velocities/footsteps into joint torques while keeping the robot balanced.

### a. Desired approach: Perceptive-BFM RL

### b. RL-Augmented MPC (strongest pattern)

A high-level RL agent provides gait and navigation commands to a low-level locomotion MPC. The RL
handles contact timing (which is combinatorial and hard for MPC), while the MPC enforces dynamics
and stability.

This has been validated on platforms from **50 kg to a 120 kg wheeled-legged humanoid (Centauro)**,
with **zero-shot sim-to-real transfer without domain randomization**.

### c. Alternative: iWalker's hierarchical BLO

iWalker uses a neural visual planner that processes depth images and goals into waypoints, plus a
step controller that outputs the next feasible footstep for low-level whole-body control.

Critically, it infuses MPC-based physical constraints into the learned networks via **bi-level
optimization (BLO)**, so the learned plans remain dynamically feasible. This eliminates the need
for a complex online map in the local loop, while still grounding the policy in physics.

---

## Layer 4: Training & Deployment Pipeline

> **Note:** The original `.txt` plan labeled this section as a second "Layer 3". It is renumbered
> here as **Layer 4** to keep the layer sequence unambiguous. Content is unchanged.

Do not train on the robot. Use **Isaac Lab** for massively parallel RL training, then deploy
through **ROS 2 + ONNX Runtime**.

A concrete open-source precedent is the **Encos Hunter 130**: the software stack goes

```
motor driver → joint SDK → Isaac Lab training (PPO + AMP) → ROS 2 Jazzy + ONNX deployment
```

Policies are exported to ONNX and inferred onboard with ONNX Runtime.

NVIDIA's own humanoid stack follows the same pattern: Isaac Lab for whole-body RL and synthetic
navigation data, then Isaac ROS to connect learned skills to ROS 2.

---

## Layer 5: Safety Supervisor (The Unsexy but Essential Layer)

> **Note:** The original `.txt` plan labeled this section as "Layer 4". It is renumbered here as
> **Layer 5** for the same reason as above. Content is unchanged.

Because RL policies can fail unpredictably, wrap the entire stack in a classical safety monitor:

- **Hard collision stop** from the Layer-0 OctoMap/elevation map, independent of the RL policy.
- **Velocity and torque limits** enforced by a low-level safety controller, not by the neural
  network.
- **Fallback to a conservative classical controller** (e.g., a simple DWA or standby balance
  controller) if the RL policy outputs NaN or exceeds safety bounds.

---

See the [root README](../README.md) for the container and CI setup.
