# Manipulation

MoveToPose and Home move the tool. Pick and Place also change the relationship between the gripper
and a persistent object ID. Use direct motion for contact and carrying. Each skill returns a status,
message and, on refusal or failure, a code describing what happened. Busy requests are rejected.
[Skill results](../robot_skill_stack/runtime/skill.py) · [Motion strategies](motion_planning.md)

## Pick

1. Select a fresh, visible object with usable geometry. The primitive grasp planner proposes a
   top-down parallel-jaw grasp for a box, sphere or supported cylinder orientation. It checks
   gripper aperture, support and palm clearance, known neighboring objects and endpoint
   reachability. Franka's usable width is 75 mm.
2. Open and approach. Recheck the observed position before closing. A displacement over 20 mm can
   trigger a local replan, up to two retries.
3. Reserve the ID as uncertain before closing. Inspect finger-position feedback, record the
   object-to-tool offset on confirmed attachment and verify that the grasp survives the lift. The
   object can be occluded inside the gripper.

Finger positions can distinguish an empty closure from an intermediate opening under load. They
cannot identify the object or detect every slip.
[Grasp planner](../robot_skill_stack/manipulation/grasping/primitive.py) ·
[Pick skill](../robot_skill_stack/manipulation/skills/pick.py)

## Carry and place

**Home** returns to the measured startup tool pose. While carrying, suspect finger feedback triggers
a hold and a bounded grasp check. Confirmed loss clears the attachment and marks the object
invisible until a fresh observation. Unresolved uncertainty retains the ID and blocks further
automatic manipulation. After interruption, inspect the held state before retrying.
[Held-state logic](../robot_skill_stack/manipulation/held_state.py)

**Place** takes an object-center target in world meters and uses the measured attachment offset to
calculate the tool target. Once the held ID and semantic source are valid, Place reads one fresh
mapping publication. It checks every voxel intersecting the held object's axis-aligned target box
plus 5 mm clearance, in one batch. Any occupied cell or any part outside the map refuses the
request before motion or release. A block can therefore rule out a destination even if it has no
semantic track. FREE and UNKNOWN are both permitted. A successful query means no known occupancy
conflict. Rotated rectangular payloads retain the approximation from their
estimated world-axis dimensions.

For floor contact, set the requested center Z to half the estimated object height. The requested
bottom can touch world Z = 0. Penetration greater than 1 nm is refused. Clearance
stops at the floor. For RGB-D floor contact only, the query skips the single voxel layer containing
Z = 0. Very thin obstacles confined to that layer can be missed. GT checks every intersecting layer.

After acceptance, Place checks reachability, approaches, descends, verifies opening and retreats.
A short-lived pose hint lets perception reassociate the released object with its original ID.

| Mode | Completion |
|---|---|
| `stable` (default, used by the GUI) | Requires a confirmed release, successful retreat and a visible object with an observed center within 50 mm of the target. The independent two-cube native test checks physical placement within 25 mm. |
| `release` (skill API) | Allows an intentional drop. Reachability, target occupancy, opening and retreat still apply. Landing accuracy is unmeasured. |

A confirmed release persists even if retreat or position verification fails. `release_confirmed`,
`retreat_ok` and `placement_verified` distinguish those outcomes. An occupied target leaves the
object held. The robot filter removes the arm but can retain the payload or evidence at its former
location, so a clear destination can be refused. The one-time check covers the destination only.
Carrying motion and a released object's landing trajectory are outside its scope.
[Placement planner](../robot_skill_stack/manipulation/placement/occupancy.py) ·
[Place skill](../robot_skill_stack/manipulation/skills/place.py)

## Behavior trees

The ordinary task sequences Pick, stable Place and optionally Home. The recovery tree permits one
recovery Home and one Pick retry after an eligible early failure. A lost or uncertain grasp blocks
the retry. Both trees invoke the same asynchronous skills as the individual GUI buttons.
[Task definitions](../robot_skill_stack/orchestration/behavior_trees/tasks)
