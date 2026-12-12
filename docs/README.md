# Documentation

[Localization phase](localization-phase.md) — how the GLIM SLAM phase is
built (zero-latency GT display, spawn-anchor invariant, map-growth sync),
what it achieved, and its recorded results, with generated plots and
animations. Assets live in [localization/](localization/).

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
