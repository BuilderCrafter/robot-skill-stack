"""Placement uses a single bounded batch from a fresh occupancy-only publication."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robot_skill_stack.common.types import Pose
from robot_skill_stack.manipulation.placement import OccupancyPlacementPlanner, PlacementFailureReason as Reason
from robot_skill_stack.world.model import WorldObject
from robot_skill_stack.world.spatial_mapping import GridSpec, MappingReadView, OccupancyMap


def placement_fixture(*, occupied=(), unknown=(), rgbd=False):
    # Binary-exact boundaries and one clipped X cell.
    spec = GridSpec((0., -.5, -.0625), (.79, .5, .5), .03125)
    grid = OccupancyMap(spec)
    grid.replace(occupied, unknown, timestamp=3., now=3.)
    view = MappingReadView(grid.snapshot(now=3.), 3.25, 5., 1.)
    settings = SimpleNamespace(source='rgbd' if rgbd else 'ground_truth', max_frame_age=.5,
                               stale_after=1., automatic_robot_filter=True)
    source = SimpleNamespace(generation=0, settings=settings, snapshot=Mock(return_value=view))
    return source, OccupancyPlacementPlanner(lambda: source)


class OccupancyPlacementTests(unittest.TestCase):
    obj = WorldObject('held', size=np.full(3, .0625))
    target = Pose([.25, 0., .125])

    def test_free_unknown_and_locally_expired_cells(self):
        for unknown in ((), [(8, 16, 6)]):
            source, planner = placement_fixture(unknown=unknown)
            view = source.snapshot.return_value
            with patch.object(MappingReadView, 'query_many', autospec=True, side_effect=MappingReadView.query_many) as batch:
                result = planner.evaluate(self.obj, self.target)
            source.snapshot.assert_called_once_with()
            batch.assert_called_once()
            self.assertTrue(result.ok)
            self.assertIsNone(view.obstacles)
            self.assertIsNone(view.inferred)
            self.assertEqual(result.details['unknown'], len(unknown))
            self.assertEqual(result.details['free'] + len(unknown), result.details['queried_voxels'])
            source.snapshot.return_value = replace(view, evidence_ttl=.1)
            expired = planner.evaluate(self.obj, self.target)
            self.assertTrue(expired.ok)
            self.assertEqual(expired.details['queried_voxels'], expired.details['unknown'])

    def test_edge_overlap_exact_boundary_and_partial_last_cell(self):
        source, planner = placement_fixture(occupied=[(6,16,6)])
        # Clearance enters cell 6, whose center lies outside the placement box.
        self.assertEqual(planner.evaluate(self.obj, self.target).failure_reason, Reason.TARGET_OCCUPIED)
        exact = OccupancyPlacementPlanner(lambda: source, clearance=0.)
        result = exact.evaluate(self.obj, self.target)
        self.assertTrue(result.ok)
        self.assertEqual(result.details['queried_voxels'], 8)
        decimal = GridSpec((-.3,-.6,-.02), (.85,.6,1.12), .01)
        center = np.array([.45,0.,.025])
        indices = decimal.intersecting_indices(np.maximum(center-.025-.005, [-1.,-1.,0.]), center+.025+.005)
        self.assertEqual(len(indices), 6 * 6 * 6)
        source, planner = placement_fixture(occupied=[(25,16,6)])
        edge = Pose([.79 - .03125 - .005, 0., .125])
        self.assertEqual(planner.evaluate(self.obj, edge).failure_reason, Reason.TARGET_OCCUPIED)
        self.assertEqual(planner.evaluate(self.obj, edge.translated([.001,0,0])).failure_reason, Reason.OUT_OF_BOUNDS)

    def test_floor_contact_only_for_filtered_rgbd_and_only_in_contact_layer(self):
        floor = Pose([.25, 0., .03125])
        for rgbd, layer, ok in ((True,2,True), (True,3,False), (False,2,False)):
            _, planner = placement_fixture(occupied=[(8,16,layer)], rgbd=rgbd)
            self.assertEqual(planner.evaluate(self.obj, floor).ok, ok)
        _, planner = placement_fixture(occupied=[(8,16,2)], rgbd=True)
        self.assertEqual(planner.evaluate(self.obj, floor.translated([0,0,.001])).failure_reason, Reason.TARGET_OCCUPIED)
        self.assertEqual(planner.evaluate(self.obj, floor.translated([0,0,-.001])).failure_reason, Reason.INVALID_TARGET)

    def test_source_age_status_generation_and_filter(self):
        source, planner = placement_fixture(rgbd=True)
        view = source.snapshot.return_value
        empty = OccupancyMap(view.spec).snapshot(now=3.)
        for bad in (MappingReadView(empty, 3.25, 5., 1.), replace(view, evaluated_at=3.5), replace(view, status='closed'), replace(view, status='error'),
                    replace(view, status='waiting')):
            source.snapshot.return_value = bad
            self.assertEqual(planner.evaluate(self.obj, self.target).failure_reason, Reason.MAPPING_UNAVAILABLE)
        source.snapshot.return_value = view
        source.generation = 1
        self.assertEqual(planner.evaluate(self.obj, self.target).failure_reason, Reason.MAPPING_UNAVAILABLE)
        source.generation = 0
        source.settings.automatic_robot_filter = False
        for p in (planner, OccupancyPlacementPlanner(lambda: None)):
            self.assertEqual(p.evaluate(self.obj, self.target).failure_reason, Reason.MAPPING_UNAVAILABLE)

    def test_requires_world_frame_and_finite_positive_dimensions(self):
        _, planner = placement_fixture()
        self.assertEqual(planner.evaluate(self.obj, Pose([0,0,0], frame='base')).failure_reason, Reason.INVALID_TARGET)
        for size in (None, (0,1,1), (np.nan,1,1)):
            self.assertEqual(planner.evaluate(WorldObject('held', size=size), self.target).failure_reason, Reason.OBJECT_SIZE_UNKNOWN)
