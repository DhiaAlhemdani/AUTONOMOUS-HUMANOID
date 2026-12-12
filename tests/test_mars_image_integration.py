"""Build and launch glue for the Mars working-image payload.

Dockerfile, source-contract, launcher, and patch assertions run everywhere:
the CI image copies the Dockerfile, ``src/``, and ``docker/`` into
``/workspace``. Only the binary-asset check skips when ``models/`` is absent,
because images carry the assets under ``/opt/humanoid`` instead of the
checkout path.
"""

import re
import site
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile"
LAUNCHER = ROOT / "docker" / "run-glim-mars.sh"
PATCH = ROOT / "docker" / "patches" / "mujoco-warp-heightfield-index.patch"
MARS_SCENE = ROOT / "src" / "g1_sim" / "g1_sim" / "mars_scene.py"
HOLOSOMA = ROOT / "src" / "g1_sim" / "g1_sim" / "holosoma_policy.py"
LOCOMOTION = ROOT / "src" / "g1_sim" / "g1_sim" / "locomotion.py"


def read(path):
    return path.read_text(encoding="utf-8")


class DockerfileGlueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = read(DOCKERFILE)

    def test_mars_assets_copy_to_runtime_paths(self):
        self.assertIn("COPY models/mars /opt/humanoid/mars", self.text)
        self.assertIn("COPY models/policies /opt/humanoid/policies", self.text)

    def test_mesh_is_gunzipped_to_the_path_the_scene_loads(self):
        self.assertIn("RUN gunzip /opt/humanoid/mars/mars_terrain.obj.gz", self.text)

    def test_locomotion_policy_env_matches_working_image(self):
        self.assertIn("ENV G1_LOCOMOTION_POLICY=holosoma", self.text)

    def test_warp_heightfield_patch_applies_with_dry_run_first(self):
        self.assertIn("mujoco-warp-heightfield-index.patch", self.text)
        self.assertIn("patch --dry-run -p1", self.text)
        self.assertIn("patch -p1", self.text)

    def test_glim_diagnostics_shipped_for_the_test_modules_that_load_them(self):
        # Seven tests import tools/glim_diagnostics by path; without this COPY
        # every root-only build (including CI) dies with loader errors.
        self.assertIn("COPY tools/glim_diagnostics /workspace/tools/glim_diagnostics",
                      self.text)

    def test_native_ray_object_compiles_after_colcon_install(self):
        self.assertIn("native_rays.c", self.text)
        colcon_at = self.text.index("colcon build")
        compile_at = self.text.index("_g1_ray_batch.so")
        self.assertGreater(
            compile_at, colcon_at,
            "the shared object must land in the colcon install space")
        self.assertIn(
            "-o /workspace/install/lib/python3.12/site-packages/"
            "g1_sim/_g1_ray_batch.so",
            self.text)


class AssetPathContractTest(unittest.TestCase):
    """Absolute paths in the payload agree with the Dockerfile's COPYs."""

    @classmethod
    def setUpClass(cls):
        cls.dockerfile = read(DOCKERFILE)

    def test_mars_scene_reads_the_copied_asset_directory(self):
        self.assertIn('ASSET_DIR = "/opt/humanoid/mars"', read(MARS_SCENE))
        self.assertIn("COPY models/mars /opt/humanoid/mars", self.dockerfile)

    def test_policy_module_reads_the_copied_policy_directory(self):
        self.assertIn(
            'POLICY = Path("/opt/humanoid/policies/fastsac_g1_29dof.onnx")',
            read(HOLOSOMA))
        self.assertIn("COPY models/policies /opt/humanoid/policies",
                      self.dockerfile)

    def test_locomotion_default_policy_is_holosoma(self):
        self.assertIn(
            '_g1_policy_os.environ.get("G1_LOCOMOTION_POLICY", "holosoma")',
            read(LOCOMOTION))

    def test_checkout_carries_the_binary_assets(self):
        if not (ROOT / "models").is_dir():
            self.skipTest("models/ is not part of this filesystem")
        self.assertTrue((ROOT / "models" / "mars" / "mars_terrain.obj.gz").is_file())
        self.assertTrue(
            (ROOT / "models" / "policies" / "fastsac_g1_29dof.onnx").is_file())


class WarpPatchTest(unittest.TestCase):
    def test_patch_swaps_group_slot_indexing_for_geom_data_id(self):
        if not PATCH.is_file():
            self.skipTest("patch file is not part of this filesystem")
        text = read(PATCH)
        self.assertIn("-      nrow = hfield_nrow[g1]", text)
        self.assertIn("+      nrow = hfield_nrow[geom1_dataid]", text)

    def test_installed_warp_source_carries_the_fix_when_present(self):
        try:
            bases = site.getsitepackages()
        except AttributeError:  # pragma: no cover - exotic interpreters
            bases = []
        hits = [p for base in bases
                for p in Path(base).glob("**/mujoco_warp/_src/collision_convex.py")]
        if not hits:
            self.skipTest("mujoco_warp is not installed here")
        self.assertIn("hfield_nrow[geom1_dataid]",
                      hits[0].read_text(encoding="utf-8"))


class MarsLauncherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not LAUNCHER.is_file():
            raise unittest.SkipTest(
                "docker/run-glim-mars.sh is not part of this filesystem")
        cls.text = read(LAUNCHER)

    def test_script_parses_with_bash(self):
        subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)

    def test_default_image_is_the_single_runtime_image(self):
        # The Track-3 work alias was dropped (docs Phase D, 2026-12-11):
        # the launcher defaults to the single-image build and must not
        # reference the retired alias at all.
        self.assertIn("image=autonomous-humanoid:glim-gpu", self.text)
        self.assertNotIn("glim-gpu-work-6b7e8e48", self.text)

    def test_docker_calls_route_through_the_context_array(self):
        self.assertIn("docker_cmd=(docker)", self.text)
        self.assertIn('docker_cmd+=(--context "$context_arg")', self.text)
        for line in self.text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            self.assertIsNone(
                re.search(r"\bdocker\s+(run|inspect|image)\b", stripped),
                f"direct docker call bypasses --context: {stripped}")

    def test_never_deletes_images_volumes_or_maps(self):
        for token in (r"\brmi\b", r"\bprune\b", r"volume\s+rm\b",
                      r"system\s+prune\b"):
            self.assertIsNone(re.search(token, self.text), token)

    def test_nvidia_override_is_asserted_after_the_rewrite(self):
        self.assertIn("__GLX_VENDOR_LIBRARY_NAME': 'nvidia'", self.text)
        self.assertIn("LIBGL_ALWAYS_SOFTWARE': '0'", self.text)
        self.assertIn("grep -F -c", self.text)

    def test_fresh_run_directory_per_launch(self):
        self.assertIn("glim-mars-fast-render-$(date +%Y%m%d-%H%M%S)-$$",
                      self.text)

    def test_working_configuration_arguments(self):
        for arg in ("viewer_max_fps:=20.0", "physics_backend:=cpu",
                    "cuda_graph:=false", "glim_backend:=gpu",
                    "performance_logging:=true", "map_viewer:=true",
                    "control_panel:=true", "run_directory:=$run"):
            self.assertIn(arg, self.text)

    def test_maps_volume_mounts_and_survives(self):
        self.assertIn("-v g1-rtabmap:/data", self.text)

    def test_xauthority_is_throwaway_and_cleaned_up(self):
        self.assertIn("mktemp -d", self.text)
        self.assertIn("trap 'rm -rf \"$tmp\"' EXIT", self.text)
        self.assertIn("xauth nlist", self.text)


if __name__ == "__main__":
    unittest.main()
