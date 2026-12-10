"""Experimental Mars heightfield foot collision adjustment."""
import mujoco


def configure_mars_foot_contacts(spec):
    # Do not alter other scenes.
    if spec.geom("mars_ground") is None:
        return

    for body_name in ("left_ankle_roll_link", "right_ankle_roll_link"):
        body = spec.body(body_name)
        if body is None:
            raise RuntimeError(f"Missing {body_name}")
        geom = body.first_geom()
        changed = 0
        while geom is not None:
            if (geom.type == mujoco.mjtGeom.mjGEOM_SPHERE
                    and abs(float(geom.size[0]) - 0.005) < 1e-7):
                # Preserve the nominal bottom in the foot's local frame.
                geom.size[0] = 0.020
                geom.pos[2] += 0.015
                changed += 1
            geom = body.next_geom(geom)
        if changed != 4:
            raise RuntimeError(
                f"{body_name}: expected 4 original foot spheres, found {changed}"
            )
