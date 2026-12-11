"""Pin the single-image runtime build's structure and build script.

docker/Dockerfile.runtime replaces routine use of the three-stage stack: it is
self-contained (no FROM autonomous-humanoid:*) and orders pinned native layers
below volatile src/ layers so src edits never recompile GTSAM/GLIM. These tests
fail closed if either property regresses.
"""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class RuntimeDockerfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "docker" / "Dockerfile.runtime"
        cls.text = cls.path.read_text()

    def test_self_contained_from_ros_only(self):
        """No chain bases: the whole stack must build from public images."""
        self.assertIn("FROM ros:jazzy-ros-base AS base", self.text)
        for line in self.text.splitlines():
            stripped = line.strip()
            if stripped.startswith("FROM "):
                self.assertNotIn(
                    "autonomous-humanoid", stripped,
                    "Dockerfile.runtime must not FROM an autonomous-humanoid "
                    "image; it has to be self-contained (line: %r)" % stripped,
                )

    def test_all_source_revisions_pinned(self):
        for pin in (
            "GTSAM_REV=3ad4b4c3cb28394c9597f48fa02dad361c8450e3",
            "GTSAM_POINTS_REV=00f9fca52b8a24abce3d7ce04f290f135a7615e6",
            "GLIM_REV=241484f0cbc7886649d4c2566c5518f7e6fcd8d9",
            "GLIM_ROS_REV=dc567a1d17c69a6deb8e2f275d0d5c90af6990b0",
            "KISS_ICP_REV=1ffa7d7512f10bfc8b1185095011fa31184019e3",
            "MENAGERIE_REV=79a68d43c43bf2a2b281495be4c0fe7759506db2",
        ):
            self.assertIn(pin, self.text, "missing revision pin: %s" % pin)

    def test_stable_native_layers_below_volatile_src(self):
        """THE invariant: pinned native builds precede COPY src.

        A src/ edit must invalidate only the light tail (pip is above src too),
        never GTSAM/GLIM/CUDA - that is the whole point of the single image.
        """
        src = self.text.index("COPY src /workspace/src")
        for marker in (
            "github.com/borglab/gtsam",          # GTSAM clone (native)
            "opt/glim_ws",                       # GLIM CPU colcon (native)
            "opt/glim_gpu_ws",                   # GLIM CUDA colcon (cuda_native)
            "libgtsam_points_cuda.so",           # CUDA gtsam_points (cuda_native)
            "COPY --from=cuda_toolkit",          # CUDA toolkit copy (cuda_native)
        ):
            self.assertLess(
                self.text.index(marker), src,
                "stable layer %r must sit below COPY src" % marker,
            )

    def test_glim_native_builds_need_no_workspace_source(self):
        """glim_ros has no g1_sim dependency; the native stages run before
        src/ exists, so their colcon/verify commands must not source
        /workspace/install/setup.bash (it does not exist yet there)."""
        for line in self.text.splitlines():
            if "packages-select glim" in line or "verify-glim-linkage /opt/glim-deps" in line:
                self.assertNotIn(
                    "/workspace/install/setup.bash", line,
                    "native GLIM command must not depend on the workspace "
                    "install (line: %r)" % line[:120],
                )

    def test_runtime_stage_features_present(self):
        self.assertIn('ENTRYPOINT ["/glim-gpu-entrypoint.sh"]', self.text)
        self.assertIn("g1_glim_smoke", self.text, "build-time GLIM smoke test")
        self.assertIn("verify-glim-linkage", self.text, "linkage verification")
        self.assertIn("glim_ros2-map-snapshot.patch", self.text, "pinned ROS patch")
        self.assertIn("colcon build --merge-install", self.text, "workspace colcon")
        self.assertIn("native_ray", self.text, "native ray batch compile")
        self.assertIn("glim-gpu-entrypoint", self.text)


class RuntimeScriptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "docker" / "build-runtime.sh"
        cls.text = cls.path.read_text()

    def test_builds_runtime_dockerfile_with_stable_tag(self):
        self.assertIn("-f docker/Dockerfile.runtime", self.text)
        self.assertIn("tag=autonomous-humanoid:glim-gpu", self.text)
        self.assertIn("-t \"$tag\"", self.text)
        self.assertIn("--network=host", self.text)
        self.assertIn("--context", self.text, "explicit docker context support")

    def test_records_stack_manifest(self):
        self.assertIn("stack-build-manifest-", self.text)
        self.assertIn('"stage": "runtime"', self.text)
        self.assertIn("action", self.text)

    def test_never_removes_or_retags_images(self):
        for forbidden in ("rmi", "prune", "system df"):
            self.assertNotIn(forbidden, self.text, forbidden)

    def test_bash_syntax(self):
        result = subprocess.run(
            ["bash", "-n", str(self.path)],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
