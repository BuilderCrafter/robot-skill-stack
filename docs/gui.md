# Isaac GUI

Launch Isaac with the repository wrapper, open the matching stage and select the TOML in **Scene
Profile**. The field accepts repository-relative and absolute paths. **Initialize Runtime** creates
the backend, skills and sources for that stage. To switch, finish the active operation, release
any held object and press **Shutdown Runtime**. Select another compatible profile or edit the same
TOML on disk, then press **Initialize Runtime**. Initialization rereads the file and resets the World
with the existing robot prim. Shutdown leaves the stage open and the timeline under Isaac's control.
[Installation and launch](../README.md) · [Scene profiles](configuration.md)

| Control | What it does |
|---|---|
| Shutdown Runtime | Closes runtime workers, sensors, callbacks and the backend, and clears the panel's object selection. Available while idle with an empty gripper and no pending confirmation. |
| Object ID or WorldModel row | Selects a persistent object for Pick or a behavior tree. Rows display measured class, pose, size, visibility and held state. Lost IDs can remain visible *as rows*. |
| Move / Move To | Moves the tool to **Target XYZ** in world meters, preserving its current orientation. |
| Pick / Place | Picks the selected visible, graspable object. Place uses the held ID and interprets **Target XYZ** as the desired **object center**. GUI placement uses stable mode. |
| Home | Returns to the tool pose captured at initialization. Direct mode can do this while carrying an object. |
| Pick & Place / Recovery | Runs the ordinary task or the version with one eligible Home-and-retry after a failed Pick. |
| Clear Lost | Removes unprotected lost records and their tracker IDs. Held objects and active placement hints are protected. |
| Clear Held State | After operator confirmation, clears the selected attachment in software while idle. The fingers stay where they are. Inspect the physical scene before clearing an uncertain grasp. |

The panel refreshes from the cached WorldModel at roughly 5 Hz. A listed object can be lost, and
accurate geometry can go stale. Stale or failed observations disable Pick, Place and
observation-dependent tasks. Readiness, held-state and busy checks govern the other controls. After
Stop/Play, wait for fresh observations and reinitialize if the backend reports that it is
unavailable. [Panel controls](../exts/robot_skill_stack.ui/robot_skill_stack_ui/ui/panel.py) ·
[Skill outcomes](manipulation.md)
