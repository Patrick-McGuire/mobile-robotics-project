# Third-party code in this repo

**Do not publish this repository (or push it to a public host) without permission from the owners below.**
The BlueBoat sim packages are not public yet, and wr2_sim lives on WHOI's private GitLab.

| Path | Origin | What is kept |
|---|---|---|
| `whoi/wr2_ocean` | WHOI `wr2_sim` repo (git.whoi.edu/whoi-ros/wr2_sim): ocean model | sources only (tests and README removed) |
| `whoi/wr2_sim` | WHOI `wr2_sim` | only the `wr2_ocean_physics` plugin library (Ocean, VehicleHydrodynamics, Thruster, Gps) and `description/sim_macros.xacro` with the macros the BlueBoat uses (hydrodynamics, added mass, IMU, GPS). The DVL, depth-sensor, fin, drop-weight and pressure plugins, the real-boat nodes, GUI plugin, worlds, models, launch files and scripts were removed, as were `wr2_base` and the `ds_*` message packages they needed |
| `blueboat/blueboat_sim` | WHOI (Nathan McGuire): BlueBoat physics model | `urdf/` and `meshes/` only (launch files, configs, scripts and README removed) |
| `blueboat/blueboat_core` | WHOI `blueboat_core` | `urdf/` and `meshes/` only |

There are no local patches to the vendored sources beyond removals. The spawn-time SDF fixes WHOI's `urdf_spawner.py` did (moving
`<fluid_added_mass>` into the link inertial) live on in `src/marsh_bringup/marsh_bringup/spawn.py`, with one addition: hull contact friction.

Obtained from Nathan McGuire (WHOI) for this course project. Check each `package.xml` before redistributing; licenses are marked `TODO`.

Our own code lives in `src/marsh_bringup`, `tools/` and `docs/` (not third party).
