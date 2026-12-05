"""Analytic calibrated depth frames for SDK-free multiview tests."""
from robot_skill_stack.world.common.camera import DepthFrame
from tests.support.primitive_scene import render


def analytic_frames(solids, *, eyes=((1.05, .55, .90), (.25, -.85, .65)), seed=1, noise=0.):
    frames = []
    for index, eye in enumerate(eyes):
        frame = render(solids, eye=eye, resolution=(320, 240), seed=seed+index, noise=noise)
        # The analytic renderer uses integer pixel centres. Convert its calibration
        # explicitly so the new production projector uses Isaac's half-pixel centres.
        k = frame.intrinsics.copy()
        k[0, 2] += .5
        k[1, 2] += .5
        frames.append(DepthFrame(str(index), (1, .1), frame.depth, k, frame.world_from_camera, 1., frame.rgb))
    return frames
