from __future__ import annotations

import unittest
import numpy as np

from robot_skill_stack.common.rotations import quat_matrix
from robot_skill_stack.common.types import Pose
from robot_skill_stack.manipulation.grasping import GraspFailureReason as Reason, SimplePrimitiveGraspPlanner
from robot_skill_stack.world.model.entities import WorldObject
from robot_skill_stack.world.model.primitives import PrimitiveGeometry as Geometry, PrimitiveShape as Shape
from robot_skill_stack.world.model.world_model import WorldModel


def solid(kind="cylinder", *, length=.10, radius=.02, yaw=0., horizontal=False, size=(.05, .05, .05)):
    if kind == "cube":
        g = Geometry(Shape.CUBE, 1, box_size=size, yaw=yaw)
        c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
        extent = np.array([c*size[0]+s*size[1], s*size[0]+c*size[1], size[2]])
    elif kind == "sphere":
        g, extent = Geometry(Shape.SPHERE, 1, radius=radius), np.full(3, 2*radius)
    else:
        axis = np.array([np.cos(yaw), np.sin(yaw), 0]) if horizontal else np.array([0., 0., 1.])
        g = Geometry(Shape.CYLINDER, 1, radius=radius, length=length, axis=axis)
        extent = np.abs(axis)*length+2*radius*np.sqrt(1-axis*axis)
    return WorldObject("target", kind, Pose([.45, 0, extent[2]/2]), extent, geometry=g, visible=True)


class GraspClearanceTests(unittest.TestCase):
    def planner(self, **kwargs):
        return SimplePrimitiveGraspPlanner(support_plane_z=0., **kwargs)

    def good(self, obj, **kwargs):
        planner = self.planner(**kwargs)
        result = planner.plan(obj)
        self.assertTrue(result.ok, (result.failure_reason, result.message, result.details))
        d = result.details
        self.assertGreaterEqual(d["palm_clearance_m"]+1e-9, planner.safety.clearance)
        self.assertGreaterEqual(d["support_clearance_m"]+1e-9, planner.safety.clearance)
        self.assertGreaterEqual(result.plan.pre_grasp.position[2]-planner.gripper.fingertip_offset,
                                d["object_top_z_m"]+planner.safety.approach_clearance-1e-9)
        return result

    def test_tall_upright_cylinder_grasps_upper_sides_not_center(self):
        result = self.good(solid())
        self.assertAlmostEqual(result.plan.grasp.position[2], .075)
        self.assertAlmostEqual(result.details["grasp_height_shift_m"], .025)
        self.assertGreater(result.details["contact_band_z_m"][0], .05)

    def test_sphere_keeps_equator_inside_contact_band(self):
        obj = solid("sphere", radius=.025)
        result = self.good(obj)
        lo, hi = result.details["contact_band_z_m"]
        self.assertLess(lo, obj.pose.position[2])
        self.assertGreater(hi, obj.pose.position[2])
        self.assertIsNone(obj.geometry.yaw)

    def test_lying_cylinder_closes_perpendicular_to_axis(self):
        obj = solid(horizontal=True, yaw=.63)
        result = self.good(obj)
        closing = quat_matrix(result.plan.grasp.orientation)[:, 1]
        self.assertAlmostEqual(closing @ obj.geometry.axis, 0)
        self.assertAlmostEqual(result.details["required_width_m"], .04)
        self.assertAlmostEqual(result.plan.grasp.position[2], .02)

    def test_thin_object_cannot_force_fingertips_through_table(self):
        result = self.planner().plan(solid("cube", size=(.04, .04, .01)))
        self.assertEqual(result.failure_reason, Reason.INSUFFICIENT_CLEARANCE)

    def test_wide_primitives_rejected(self):
        objects = (solid("sphere", radius=.05), solid(radius=.05),
                   solid(horizontal=True, radius=.05), solid("cube", size=(.09, .09, .05)))
        for obj in objects:
            with self.subTest(shape=obj.geometry):
                self.assertEqual(self.planner().plan(obj).failure_reason, Reason.OBJECT_TOO_LARGE)

    def test_rectangular_box_selects_feasible_face_pair(self):
        obj = solid("cube", size=(.12, .04, .05), yaw=.41)
        result = self.good(obj)
        self.assertAlmostEqual(result.details["required_width_m"], .04)
        self.assertAlmostEqual(quat_matrix(result.plan.grasp.orientation)[:, 1] @ [np.cos(.41), np.sin(.41), 0], 0)

    def test_alternate_orientation_can_avoid_known_obstacle(self):
        obj = solid("sphere", radius=.025)
        wm = WorldModel(); wm.register(obj)
        wm.register(WorldObject("neighbor", pose=Pose([.45, .052, .015]), size=[.016, .016, .03], visible=True))
        result = self.good(obj, world_model=wm)
        self.assertTrue(result.details["rejected_candidates"])
        self.assertIn("neighbor", result.details["checked_object_ids"])
        self.assertGreater(result.details["orientation_change_rad"], .1)

    def test_object_lift_sweep_is_checked_not_only_hand(self):
        obj = solid(horizontal=True, length=.20); wm = WorldModel(); wm.register(obj)
        wm.register(WorldObject("overhang", pose=Pose([.53, 0, .09]), size=[.01, .01, .01], visible=True))
        result = self.planner(world_model=wm).plan(obj)
        self.assertEqual(result.failure_reason, Reason.APPROACH_BLOCKED)
        self.assertEqual(result.details["blocked_part"], "held_object_lift")

    def test_visible_unknown_geometry_does_not_mean_free_space(self):
        obj = solid(); wm = WorldModel(); wm.register(obj)
        wm.register(WorldObject("unknown", pose=Pose([.4, 0, .1]), visible=True))
        result = self.planner(world_model=wm).plan(obj)
        self.assertEqual(result.failure_reason, Reason.APPROACH_BLOCKED)
        self.assertEqual(result.details["blocked_part"], "unknown_obstacle_geometry")

    def test_unsupported_tilts_are_not_silently_upright(self):
        obj = solid(); obj.geometry.axis = np.array([1., 0, 1.])/np.sqrt(2)
        self.assertEqual(self.planner().plan(obj).failure_reason, Reason.UNSUPPORTED_ORIENTATION)
        obj = solid("cube"); obj.pose.orientation = np.array([np.cos(.3), np.sin(.3), 0, 0])
        self.assertEqual(self.planner().plan(obj).failure_reason, Reason.UNSUPPORTED_ORIENTATION)


if __name__ == "__main__":
    unittest.main(verbosity=2)
