"""Local experimental Mars scene; generated assets stay outside the repository."""
import numpy as np
import mujoco

from .scene import MAPPING_BOXES, SLAM_WALL_TILES

ASSET_DIR = "/opt/humanoid/mars"

def install_mars_scene(spec):
    floor = spec.geom("floor")
    if floor is None:
        raise RuntimeError("Mars scene requires the original floor to replace")
    spec.delete(floor)

    # Keep the named mapping wall for existing LiDAR coverage code, but
    # hide and disable all old mapping/SLAM landmarks in the Mars scene.
    for collection in (MAPPING_BOXES, SLAM_WALL_TILES):
        for name, *_ in collection:
            geom = spec.geom(name)
            if geom is not None:
                geom.group = 5
                geom.contype = 0
                geom.conaffinity = 0
                geom.rgba = [0, 0, 0, 0]
    if spec.geom("mapping_wall") is None:
        raise RuntimeError("Existing LiDAR code requires the mapping_wall name")

    with np.load(f"{ASSET_DIR}/mars_heightfield_1025.npz") as f:
        heights = f["heights"].copy()
        xs, ys = f["xs"].copy(), f["ys"].copy()
    if heights.shape != (1025, 1025) or not np.isfinite(heights).all():
        raise RuntimeError("Invalid Mars heightfield")

    zmin, zmax = float(heights.min()), float(heights.max())
    if zmax <= zmin:
        raise RuntimeError("Invalid Mars height range")
    cx, cy = float((xs[0]+xs[-1])/2), float((ys[0]+ys[-1])/2)
    hx, hy = float((xs[-1]-xs[0])/2), float((ys[-1]-ys[0])/2)
    dx, dy = float(xs[1]-xs[0]), float(ys[1]-ys[0])

    spec.add_hfield(
        name="mars_hf", nrow=heights.shape[0], ncol=heights.shape[1],
        size=[hx, hy, zmax-zmin, 1.0],
        userdata=((heights-zmin)/(zmax-zmin)).ravel().astype(np.float64),
    )
    # Group 5 is excluded from the existing LiDAR mask. Contacts use this
    # approximation; LiDAR uses the original visual mesh in group 0.
    spec.worldbody.add_geom(
        name="mars_ground", type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="mars_hf", pos=[cx, cy, zmin],
        group=5, rgba=[0, 0, 0, 0],
    )

    spec.add_mesh(name="mars_visual_mesh", file=f"{ASSET_DIR}/mars_terrain.obj")
    spec.add_texture(
        name="mars_albedo", type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=f"{ASSET_DIR}/mars_albedo.png",
    )
    material = spec.add_material(name="mars_material")
    material.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "mars_albedo"
    spec.worldbody.add_geom(
        name="mars_visual", type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="mars_visual_mesh", material="mars_material",
        pos=[20.5, 17.35, 2.66], group=0, contype=0, conaffinity=0,
    )

    return None
