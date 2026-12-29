# Documentation

[Whole-body control phase](whole_body_control/whole-body-control-phase.md) —
phase plan for Layer 3: adopting Perceptive BFM (Mondo-Robotics/PMT) in the
simulated G1 stack, deliverable-by-deliverable (environment rollout →
g1_sim adapter → measurement tool → perceptive input), with the binding
measurement methodology and open questions. Approved 2026-12-13; D1
environment rollout issued.

[Localization phase](localization/localization-phase.md) — documentary record
of the GLIM SLAM phase: zero-latency GT display, spawn-anchor invariant,
map-growth sync, validation results, with plots, diagrams and footage in
[localization/resources/](localization/resources/).

[Roadmap](roadmap.md) — the original project plan, formatted as Markdown. It
covers the mapping backbone, RL navigation, Motionbricks, whole-body control,
training and deployment, and safety supervision.

[Reproducible working images and backups](reproducible-image.md) — how to
preserve a locally modified image and the `g1-rtabmap` volume, extract the
changes a working image holds beyond the repository build, and rebuild the
pinned `sim` → `glim` → `glim-gpu` stack without deleting anything.

[Mars G1 GLIM: current experimental image](mars-g1-glim-current-image.md) —
the configuration and test record of the working
`glim-mars-holosoma-isolated-viewer-join-test` image (recovered from
laptop-only documentation commit `4104ccc`).

See the [root README](../README.md) for container and GHCR instructions.
