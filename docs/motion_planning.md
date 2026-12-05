# Motion planning

The Franka backend selects one motion strategy at initialization. **Direct** is the default for
Home, MoveToPose, Pick and Place. **Global** plans empty-gripper, free-space moves in a static
environment. Both receive world-frame targets and report measured completion to the same skills.
Home targets the tool pose captured at startup.
[Strategy selection](../robot_skill_stack/integrations/isaac/manipulation/factory.py)

## Direct RMPflow

The direct controller sets a Cartesian goal and computes arm commands on successive simulator
updates. It derives velocity feedback from measured joint displacements and simulation time, checks
the tool pose against the requested tolerances, and holds the last arm position targets with zero
desired velocity on exit. Direct motion can carry a grasped object. Grasp and placement planners
check endpoints and local clearances, but RMPflow does not register scene occupancy. An accepted
endpoint gives no guarantee that the approach is unobstructed.
[Direct controller](../robot_skill_stack/integrations/isaac/manipulation/motion/direct.py) ·
[Grasp and release](manipulation.md)

## Global Lula RRT

1. **Admit the request.** Require a finite full world-frame pose, a free gripper and no intended
   contact. Each measured finger position and each available native finger target must stay within
   **1–5 mm per finger**. Verify the project-owned Franka descriptor and its certificate. IK, RRT,
   collision inspection and trajectory generation use the same robot description.
   [Collision model](../robot_skill_stack/integrations/isaac/manipulation/motion/collision_model.py)
   · [Descriptor](../config/motion/franka_enhanced_v4_2.yaml) ·
   [Certificate](../config/motion/franka_enhanced_v4_2.json)
2. **Freeze one mapping publication.** Check service health, generation, original observation age,
   box expiry and budget. Occupied mode selects the current publication. GT can wait up to five
   seconds for its first map and may admit an observed empty workspace. Reconstructed RGB-D waits up
   to five seconds for the first new accepted publication and requires robot-filtered occupancy. A
   source refusal ends the request. The selected world stays fixed for the motion.
   [Selection](../robot_skill_stack/world/spatial_mapping/frozen.py) ·
   [Obstacle sources](spatial_mapping.md)
3. **Construct and check the route.** Register the selected boxes and a finite 50 m floor cube whose
   top is at world Z = 0. Check mapped boxes against the conservative fixed-base enclosure. Solve IK
   for the requested tool pose, validate the measured start and joint goal, then run seven-joint
   Lula RRT. Check route endpoints and joint limits, sample each segment for obstacle and
   self-collision, and check floor coverage. Smoothing changes the path, so the generated trajectory
   gets its own collision and motion-limit checks.
   [Lula planner](../robot_skill_stack/integrations/isaac/manipulation/motion/lula_global.py)
4. **Execute and settle.** Apply trajectory targets to the named arm joints in simulation time.
   Monitor measured tracking error, gripper limits, cancellation and ownership. After a moving trajectory, completion requires
   the target pose and terminal joint speeds at or below 0.01 rad/s for 0.25 continuous simulation
   seconds within the three-second settling budget. The strategy closes planner resources and
   applies the final hold when it still owns the arm.
   [Global executor](../robot_skill_stack/integrations/isaac/manipulation/motion/global_rrt.py)

On the supported TGS scene, Franka initialization requests at least 255 position iterations in the
USD session layer before physics reset and Home capture. PGS uses the authored setting. The measured
effect on drift and contact manipulation is recorded in [research history](history.md).

The mounted base may touch the physical floor. Observed floor voxels can still trigger a base
refusal. Missing geometry, a stale publication or too many boxes can prevent a plan. The environment
is bounded, collision geometry is approximate, and path checks are sampled. Moving obstacles,
carried payloads and intended-contact maneuvers fall outside global planning. The independent
physical veto and contact measurements belong to the [native acceptance scenarios](validation.md).
