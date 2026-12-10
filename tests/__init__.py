"""Test package bootstrap.

The Mars probe guard (``G1_MARS_SCENE``, default ``1`` outside this
package) rejects the plain, kinematic, tethered, and feature-fixture
constructions these tests exercise. Opt into non-Mars scene mode for the
whole suite; tests that want the guard set ``G1_MARS_SCENE=1`` themselves
(patching the environment explicitly overrides this default).
"""

import os

os.environ.setdefault("G1_MARS_SCENE", "0")
