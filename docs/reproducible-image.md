# Reproducible working images and backups

This runbook makes the locally tested image
`autonomous-humanoid:glim-mars-holosoma-isolated-viewer-join-test`
reproducible from the repository **without deleting any image, volume, or
map**. It is a procedure, not a validation claim: nothing here establishes
localization accuracy, locomotion stability, or a real-time guarantee.

The full configuration and test record of the working image lives in
[Mars G1 GLIM: current experimental image](mars-g1-glim-current-image.md)
(recovered from laptop-only documentation commit `4104ccc`; see
[Recovering `4104ccc`](#recovering-the-laptop-only-documentation-commit-4104ccc)
below). Read that document first — the image tag alone does not encode the
launch settings.

## Track 3 status (2026-12-09)

Phases A and B are **complete**: the durable alias
`autonomous-humanoid:glim-gpu-work-6b7e8e48` and the
`~/image-preserve-20261210T001420Z` tars exist on the laptop, and the
image delta was integrated (`a06653a`, merged via `1bea2ac`). What remains
is **Phase C: rebuild and verify**. Run it only after PR #4 (localization
display stack) merges to `main`, so `stack-build-manifest` records a real
revision with `git_dirty: false`. The rebuild re-points `:glim-gpu` to the
repository build — permitted now that content is integrated; the durable
alias and Phase A tars are the rollback path and must not be removed.

## Provenance

- Pull request #1 from `arena/be27b33e-autonomous-humanoid` is **merged**;
  `main` is at merge commit `64880ed`, which includes `00cacfb` ("Allow
  capped MuJoCo viewer sync for GLIM runs"). Nothing from that PR is missing.
- The working image contains changes that exist **only on the laptop** — some
  as uncommitted checkout changes, some only inside the image filesystem —
  plus the documentation commit `4104ccc`, which never reached GitHub.
- The images and the `g1-rtabmap` volume live on the laptop Docker host.
  They are not available in Arena or in CI; only text artifacts (reports,
  manifests, file lists) can travel between the two.

### Docker context split (reported 2026-12-10)

The working image — the one with the verified isolated-viewer shutdown fix,
Holosoma policy and Mars geometry — is tagged
`autonomous-humanoid:glim-gpu` (ID
`sha256:6b7e8e4820e886fddd7b1bf0a1fa37e45b790ec097f5ce6dc93f3b574be449af`)
**in Docker context `default`**. The laptop's active context is
`desktop-linux`, which holds a different, older `:local` image; commands
that omit the context silently target the wrong engine (that is exactly how
the first preservation attempt reported "image not found"). Every command
below therefore passes `--context default` (the scripts' flag) or sets
`DOCKER_CONTEXT=default` (honored by `docker` and by `run-viewer.sh`).
Confirm you are looking at the working image before trusting any result:

```sh
docker --context default image inspect -f '{{.Id}}' autonomous-humanoid:glim-gpu
# expect sha256:6b7e8e48... — verify the full ID, not just the prefix
```

## Phase A — Preserve images and maps (run first, always)

`docker/preserve-artifacts.sh` writes image tars, inspect/history JSON, and a
gzip tar of each volume into one directory. It only creates files; it never
runs `rmi`, `prune`, or `volume rm`.

```sh
# From the repository root on the laptop. Write outside the checkout so the
# multi-gigabyte tars cannot be committed by accident. Note --context default:
# the active context (desktop-linux) does not hold the working image.
./docker/preserve-artifacts.sh --context default \
  --image autonomous-humanoid:glim-gpu \
  --volume g1-rtabmap \
  --output "$HOME/image-preserve-$(date -u +%Y%m%dT%H%M%SZ)"
```

- **Rebuild hazard:** Phase B/C rebuilds re-point the `glim-gpu` tag — which
  is currently the working image itself. Preserve before any rebuild, then
  immediately give the working image a durable second name (adds a name,
  deletes nothing):

  ```sh
  docker --context default tag autonomous-humanoid:glim-gpu \
    autonomous-humanoid:glim-gpu-work-6b7e8e48
  ```

- Also pass `--image autonomous-humanoid:sim` and
  `--image autonomous-humanoid:glim` if `docker --context default images`
  shows them: rebuilds re-point those tags too. Missing tags are recorded as
  failures without stopping the rest.
- The historical variant tag
  (`autonomous-humanoid:glim-mars-holosoma-isolated-viewer-join-test`) is
  kept only as a name in the configuration document; the working image now
  carries `:glim-gpu`.
- Check the printed output directory contains `manifest.txt`, one `.tar` per
  distinct image, and `g1-rtabmap__<stamp>.tar.gz`. Each saved tar is
  verified with `tar -tf`, each volume tar with `tar -tzf`.
- Expect the image tars to total roughly the uncompressed image size
  (tens of gigabytes for the CUDA stack). The script checks free space and
  fails early rather than filling the disk; use `--output` on a larger
  filesystem if needed. Volume tar size depends on how many maps `g1-rtabmap`
  holds.

## Phase B — Extract what the image has that the repository does not

0. **Before anything else**, confirm the durable alias from Phase A exists —
   the rebuild in step 1 re-points `:glim-gpu` away from the working image:

   ```sh
   docker --context default image inspect autonomous-humanoid:glim-gpu-work-6b7e8e48
   ```

   If it does not exist yet, create it now (the working image must still be
   under `:glim-gpu` for this to work).

1. Build the baseline from the **same checkout you intend to integrate into**
   (current `main`, or this branch after merge):

   ```sh
   ./docker/build-glim-stack.sh --context default sim glim glim-gpu
   ```

   **This re-points `autonomous-humanoid:glim-gpu` from the working image to
   the repository build.** The working image survives as the durable alias
   and in the Phase A tar — both must exist before you run this. Never prune
   in between. Logs are `stack-build-<stage>-<UTC>.log`;
   `stack-build-manifest-<UTC>.json` records the git commit, dirty flag, and
   resulting image IDs. Integrate and commit first so the manifest points at
   a real revision.

2. Diff the working image (via its durable alias) against that baseline:

   ```sh
   ./docker/image-delta.sh --context default \
     autonomous-humanoid:glim-gpu-work-6b7e8e48 \
     autonomous-humanoid:glim-gpu \
     image-delta-work
   ```

   Output: `delta-report.txt` (added / modified / removed inventory),
   `portable-delta/` (working-side copies of every added and modified file,
   at container paths), `files.diff`, and both images' build histories.
   Exports need free space for both filesystems; set `DELTA_TMPDIR` to a
   larger disk if needed. Nothing in Docker is modified or removed.

3. Triage each entry in `delta-report.txt`:

   | Container path | What it is | Action |
   | --- | --- | --- |
   | `/workspace/<path>` | File from the checkout | Compare with the laptop checkout (`git status`, `git diff`); commit there and push |
   | `/workspace/install/.../g1_sim/*.py` | Built copy of `src/g1_sim/g1_sim/*.py` | Edit the **source** under `src/`, never the `install/` copy |
   | `/opt/humanoid/...` | Models/assets (Mars terrain, Holosoma policy) | Add the files to the checkout and a `COPY` line in the `Dockerfile` |
   | `/opt/glim_ws`, `/opt/glim_gpu_ws`, `/opt/glim-deps` | Pinned dependency builds | Change only the pinned revisions or patches in `docker/Dockerfile.glim*` |
   | `/root`, `/tmp`, caches, `*.pyc` | Test residue / nondeterminism | Do not integrate; note and ignore |

   For files that exist **only inside the image** (no checkout counterpart),
   copy them out of `portable-delta/` into the checkout at the mapped path.
   Expected image-local items are listed under
   [Inventory](#inventory-of-not-yet-integrated-changes).

## Phase C — Rebuild and verify

1. Rebuild the stack from the integrated checkout (Phase B step 1's command
   again — same warning: it re-points `:glim-gpu`, so the durable alias and
   Phase A tar must still exist). Confirm the manifest's `git_commit` is the
   intended revision and `git_dirty` is `false`.

2. Launch with the verified settings using the ported working launcher
   (`docker/run-glim-mars.sh`), which applies the mesa→NVIDIA GLX rewrite
   itself, mounts the display stack (GT bridge, `node.py`, GLIM rviz
   config) over the image, and passes the exact `ros2 launch` arguments the
   validated runs used:

   ```sh
   ./docker/run-glim-mars.sh --context default
   ```

   The run directory under `/data` (`g1-rtabmap`) is created fresh by the
   launcher. To verify the *new* build versus the known-good image, run the
   identical command against both tags by overriding the image the script
   selects (durable alias first, repository build second), and compare the
   `G1_PERFORMANCE` lines. The image tag does not encode launch settings:
   after any rebuild, re-check `G1_GLIM_BACKEND requested=gpu physics=cpu`
   in the launch log rather than assuming defaults.

3. Verification checklist (all observational; see the configuration
   document's limitations):

   - [ ] `G1_PERFORMANCE` steady-state `real_time_factor` within the observed
         0.65–0.77 window on the same host, after kernel warm-up and without
         `physics_profiling` (profiling changes timing).
   - [ ] Viewer refresh visibly capped at 20 per wall second; physics,
         policy, and sensor cadence unchanged.
   - [ ] Fresh `/data` directory created; GLIM map grows; Ctrl+C shutdown
         lets GLIM save without errors.
   - [ ] RViz robot and map are in phase with the MuJoCo viewer: zero-latency
         GT robot (body and legs), feet seated on the terrain, and the live
         map layer filling in as G1 moves (PR #4 display stack). Record any
         symptom instead of passing it.
   - [ ] Re-run `image-delta.sh` against the rebuilt tag. Remaining
         differences under `/usr/lib/python*`, caches, and timestamps are
         expected; anything under `/workspace` or `/opt/humanoid` is a real
         integration gap.
   - [ ] Stability and map accuracy remain **unvalidated** (stationary falls
         were observed; loop closure and route accuracy need controlled
         trials). Do not treat a smooth window as validation.

### Wheelhouse curation for offline builds

If the container's network delivers a corrupted wheel (observed as
`THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE` with a
genuine pin and wrong received bytes — roughly one file per build attempt),
fetch the closure host-side where retries are cheap:

```sh
pip download --dest wheelhouse -r requirements.txt   # pip verifies each pin
cd wheelhouse && sha256sum *.whl > SHA256SUMS && cd ..
```

Then **remove wheels the base image already provides** before rebuilding:
the offline install loop must not shadow Debian-owned packages — a shadow
attempt fails with `Cannot uninstall ... RECORD file not found`. Known
base-provided packages as of Jazzy: `packaging` (24.0), `zipp` (1.0.0);
same-version `numpy` is skipped safely by pip. `pip install -r` accepts
the base versions (they satisfy the unpinned transitive requirements), so
dropping those wheels costs nothing. Commit the pinned `requirements.txt`
and the regenerated `wheelhouse/SHA256SUMS` together so the build records
`git_dirty: false`. When the wheel set grows, add each new wheel to
`scripts/fetch_wheels.py`'s `WHEELS` map in the same commit:
`test_manifest_contains_exact_wheel_names` requires the map and the
manifest to list exactly the same files.

## Phase D — Status: the working image already carries `glim-gpu`

As of 2026-12-10 the working image is tagged `autonomous-humanoid:glim-gpu`
in context `default`, so the planned promotion has effectively happened on
the laptop. What remains is protecting that image across rebuilds:

- Keep the Phase A tar and the durable alias
  (`autonomous-humanoid:glim-gpu-work-6b7e8e48`) indefinitely. Removing the
  alias would untag the working image, leaving it reachable only by raw ID
  and vulnerable to the next prune.
- Before **any** command that rebuilds or re-tags `:glim-gpu`, confirm both
  exist:

  ```sh
  docker --context default image inspect autonomous-humanoid:glim-gpu-work-6b7e8e48
  ls "$HOME"/image-preserve-*/manifest.txt
  ```

- `docker tag` only adds or re-points names; no image data is removed. Leave
  every tag in place. **Never run** `docker image prune`, `docker system
  prune`, or `docker rmi` on the stack while any needed image might be
  untagged — that is how the working image would be lost. The Phase A tars
  remain the recovery path regardless.
- The end state after successful integration: `:glim-gpu` points at the
  validated repository build, while the durable alias and the Phase A tar
  preserve the pre-integration working image for comparison and rollback.

## Phase E — Single-image runtime build (preferred for routine rebuilds)

The three-stage chain (`./docker/build-glim-stack.sh`) puts `sim` *below*
`glim`, so any change to `src/`, `scripts/`, `wheelhouse/`, `models/` or the
root `Dockerfile` invalidates the GTSAM/GLIM layers and recompiles them
(30–90 min plus re-downloads). `docker/Dockerfile.runtime` is a
self-contained multi-stage build with the order inverted:

```
cuda_toolkit → base (apt, ROS, GUI) → native (GTSAM, gtsam_points, GLIM CPU)
             → cuda_native (CUDA toolkit, gtsam_points CUDA, GLIM CUDA, probe)
             → runtime (pip, models, kiss-icp, src, colcon, tests, docs)
```

Pinned native builds sit at the bottom, everything volatile at the top: a
`src/` edit re-runs only the light tail (a colcon that is Python-plus-KISS
plus the bulk copies — minutes), and the pinned clones never re-download
unless their revision, the base image, or the apt set changes.

```sh
./docker/build-runtime.sh --context default
# optional build args:
#   --build-arg GLIM_BUILD_JOBS=$(nproc)     # default 1 (memory-safe)
#   --build-arg GLIM_CUDA_ARCHITECTURES=86   # non-Turing GPUs
#   --skip-existing                          # no-op when the tag exists
```

- Tags `autonomous-humanoid:glim-gpu` — the same tag the chain's final stage
  uses — so `run-glim-mars.sh`, `docker/Dockerfile.glim-fixture` and the
  Phase D end state are unchanged.
- Writes `stack-build-runtime-<UTC>.log` and the usual
  `stack-build-manifest-<UTC>.json` provenance manifest; never removes or
  re-tags an existing image.
- First build costs about the same as the old full stack (the CUDA base is
  already pulled and the revision pins are identical); every later `src/`
  rebuild is the light tail only.
- `docker/Dockerfile.glim*`, `./docker/build-glim-stack.sh` and the CI build
  of the root `Dockerfile` remain untouched (tests pin their structure; CI
  still produces `autonomous-humanoid:ci`).
- Fixture overlay after a runtime build:
  `docker build --network=host -f docker/Dockerfile.glim-fixture -t autonomous-humanoid:glim-fixture .`

## Recovering the laptop-only documentation commit `4104ccc`

Status (2026-12-10): resolved. `4104ccc` is pushed as part of
`origin/mars-glim-integration` (parent of the payload commit) and merged
into this branch, and its content was recovered verbatim as
[`mars-g1-glim-current-image.md`](mars-g1-glim-current-image.md) —
byte-identical to the laptop copy. The original recovery instructions
remain for reference:

```sh
# On the laptop checkout that has 4104ccc:
git log --oneline -3                     # confirm the commit is there
git format-patch -1 4104ccc --stdout > 4104ccc.patch   # portable backup

# When ready to push it (adjust the branch name to taste):
git fetch origin main
git rebase origin/main                   # main now includes PR #1 / 64880ed
git push -u origin HEAD
gh pr create --base main --title "Document the current Mars GLIM image" \
  --body "Recovers the documentation that previously failed to push."
```

If the push fails again, the error text distinguishes the usual causes: an
authentication failure means the GitHub connection needs attention (reconnect
GitHub in Arena or re-authenticate on the laptop); "fetch first" /
non-fast-forward means rebase as above; a protected branch means push a
different branch and open a PR instead. Do not discard `4104ccc` until the
recreated file is merged — then the patch file can be dropped.

## Integrated payload (merged into this branch 2026-12-10)

Phase B's delta landed in the repository as `a06653a`, pushed from the
laptop as `origin/mars-glim-integration` and merged here by `1bea2ac`:

- Mars terrain assets under `models/mars/` — the mesh stored as
  `mars_terrain.obj.gz` because the raw `.obj` exceeds GitHub's 100 MB
  per-file limit — plus the Holosoma FastSAC policy under
  `models/policies/`.
- Payload modules in `src/g1_sim/g1_sim/`: `mars_scene.py`,
  `holosoma_policy.py`, `mars_foot_contact.py`, `isolated_viewer.py`,
  `native_ray_batch.py`, `parallel_ray_batch.py`, and the modified
  `control_panel/lidar/locomotion/node/scene/simulation.py` with the
  `glim_slam.launch.py` that the working runs used.
- Native ray extension sources in `src/g1_sim/native_ray/`
  (`native_rays.c`, `install.py`, reference and smoke tests).
- The Mujoco Warp heightfield-index fix as
  `docker/patches/mujoco-warp-heightfield-index.patch`, regenerated
  against the pinned `mujoco-mjx==3.3.7` wheel from the patched file
  the image carried.

The root `Dockerfile` reproduces the working image's content: `COPY
models/...` to the runtime paths the payload reads, `gunzip` of the mesh
back to `mars_terrain.obj`, `ENV G1_LOCOMOTION_POLICY=holosoma`, the
Warp patch (dry-run checked) before `colcon build`, and the
`_g1_ray_batch.so` compile into the install space after it.
`docker/run-glim-mars.sh` is the ported working launcher (throwaway
Xauthority, mesa→NVIDIA rewrite with an assertion, fresh `/data` run
directory, exact `ros2 launch` arguments).

Still deliberately outside the repository: `image-delta-work/` and
`~/g1-build-contexts-rescue/` (host-side extraction workspaces), the
`/tmp/g1-*-patch.py` scratch scripts (reference only), run logs
(`*.log`, `*.jsonl`), and `4104ccc.patch` (its content is committed as
[`mars-g1-glim-current-image.md`](mars-g1-glim-current-image.md)).

## Guarantees and non-guarantees of these helpers

- The scripts never delete images, volumes, containers that hold data, or
  files outside their output directory. `image-delta.sh` removes only the
  helper containers it created (never started) and its own temporary
  exports.
- Large artifacts stay out of Git: `.gitignore` and `.dockerignore` exclude
  `image-preserve-*/`, `image-delta-*/`, and `stack-build-*` outputs.
- The helpers do not run the simulation, do not validate accuracy or
  stability, and do not sync anything to Arena or GHCR. CI builds CPU tests
  only; CUDA behavior is validated solely on the target host.

## Tests

`tests/test_reproducibility_toolkit.py` exercises all three scripts against
a fake `docker` (16 tests), including the never-delete guarantees and
`--context` pass-through; `tests/test_viewer_script.py` covers `--image`
(31 tests); `tests/test_mars_image_integration.py` checks the payload's
Dockerfile glue, asset-path contracts, the Warp patch, and
`docker/run-glim-mars.sh` (20 tests; only the binary-asset check skips
inside images, which carry the assets under `/opt/humanoid` instead of the
checkout path). Run them with:

```sh
python3 -m unittest tests.test_reproducibility_toolkit tests.test_viewer_script \
  tests.test_mars_image_integration -v
```
