"""Child entry point. Desktop libraries are imported only by their own viewer."""

from multiprocessing.connection import Connection
import sys
import time

import numpy as np


def color_depth(depth):
    """Viridis anchors at fixed depths from 0.2 to 2 m. Invalid returns are black."""
    valid = np.isfinite(depth) & (depth > 0)
    anchors = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]])
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    for channel in range(3):
        rgb[..., channel][valid] = np.interp(
            depth[valid], np.linspace(0.2, 2.0, len(anchors)), anchors[:, channel]
        )
    return rgb


class CameraWindow:
    title = 'Showcase - cameras'

    def __init__(self):
        import cv2

        self.cv, self.open = cv2, False

    def draw(self, rows):
        cv = self.cv
        images = []
        for path, stamp, mask_at, rgb, depth, masks in rows:
            panels = []
            for label, exposure, image in [
                ('RGB', stamp, rgb),
                ('Depth 0.2-2 m', stamp, None if depth is None else color_depth(depth)),
                ('V1 masks', mask_at, masks),
            ]:
                if image is None:
                    continue
                if image.dtype.kind == 'f':
                    image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
                panel = np.zeros((202, 256, 3), np.uint8)
                h, w = image.shape[:2]
                scale = min(256 / w, 180 / h)
                size = max(1, round(w * scale)), max(1, round(h * scale))
                pic = cv.resize(image[..., ::-1], size, interpolation=cv.INTER_NEAREST)
                x = (256 - size[0]) // 2
                panel[22 : 22 + size[1], x : x + size[0]] = pic
                cv.putText(
                    panel,
                    f'{label}  {exposure:.3f}s',
                    (5, 16),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (240, 240, 240),
                    1,
                    cv.LINE_AA,
                )
                panels.append(panel)
            if panels:
                strip = cv.copyMakeBorder(np.hstack(panels), 24, 0, 0, 0, cv.BORDER_CONSTANT)
                cv.putText(
                    strip, path, (5, 17), cv.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1, cv.LINE_AA
                )
                images.append(strip)
        if images:
            width = max(im.shape[1] for im in images)
            canvas = np.vstack(
                [cv.copyMakeBorder(im, 0, 0, 0, width - im.shape[1], cv.BORDER_CONSTANT) for im in images]
            )
            if not self.open:
                cv.namedWindow(self.title, cv.WINDOW_NORMAL)
                cv.resizeWindow(self.title, width, min(800, canvas.shape[0]))
                self.open = True
            cv.imshow(self.title, canvas)

    def alive(self):
        if not self.open:
            return True
        key = self.cv.waitKey(1) & 255
        return (
            key not in (27, ord('q')) and self.cv.getWindowProperty(self.title, self.cv.WND_PROP_VISIBLE) >= 1
        )

    def close(self):
        self.cv.destroyAllWindows()


class GeometryWindow:
    def __init__(self):
        import open3d as o3d

        self.o3d, self.vis = o3d, None

    def display(self, geometries, initial_bounds=None):
        first = self.vis is None
        if first:
            if not geometries:
                return
            self.vis = self.o3d.visualization.Visualizer()
            if not self.vis.create_window(self.title, width=840, height=600):
                raise RuntimeError('Open3D could not create a desktop window')
            self.vis.get_render_option().background_color = np.array([0.055, 0.065, 0.08])
            self.vis.get_render_option().point_size = 3.0
        self.vis.clear_geometries()
        for geometry in geometries:
            self.vis.add_geometry(geometry, reset_bounding_box=False)
        if first:
            # Frame the full mapping workspace once, even if the first map contains a single cube.
            if initial_bounds is not None:
                anchors = self.o3d.geometry.PointCloud(self.o3d.utility.Vector3dVector(initial_bounds))
                self.vis.add_geometry(anchors, reset_bounding_box=True)
                self.vis.remove_geometry(anchors, reset_bounding_box=False)
            else:
                self.vis.reset_view_point(True)
        self.vis.update_renderer()

    def alive(self):
        return self.vis is None or self.vis.poll_events()

    def close(self):
        if self.vis is not None:
            self.vis.destroy_window()


class PerceptionWindow(GeometryWindow):
    title = 'Showcase - semantic perception'

    def draw(self, packet):
        clouds, wires = packet
        g, u = self.o3d.geometry, self.o3d.utility
        geometries = []
        if clouds:
            cloud = g.PointCloud()
            cloud.points = u.Vector3dVector(np.concatenate([points for points, _ in clouds]))
            cloud.colors = u.Vector3dVector(np.concatenate([np.tile(c, (len(p), 1)) for p, c in clouds]))
            # Candidate colors take precedence over coincident neutral fused points.
            cloud.remove_duplicated_points()
            geometries.append(cloud)
        for points, edges, color in wires:
            lines = g.LineSet(u.Vector3dVector(points), u.Vector2iVector(edges))
            lines.paint_uniform_color(color)
            geometries.append(lines)
        self.display(geometries)


class MappingWindow(GeometryWindow):
    title = 'Showcase - mapping, placement and planned motion'

    def __init__(self):
        super().__init__()
        self.next_expiry = float('inf')

    def draw(self, packet):
        from .mapping import mapping_geometries

        self.packet = packet
        geometries, self.next_expiry = mapping_geometries(self.o3d, packet, time.monotonic())
        self.display(geometries, packet['bounds'])

    def alive(self):
        # Evidence can expire without another publication or while the sender is stalled.
        if time.monotonic() >= self.next_expiry:
            self.draw(self.packet)
        return super().alive()


def serve(connection, window):
    try:
        while window.alive():
            if connection.poll(0.02):
                packet = connection.recv()
                window.draw(packet)
                connection.send_bytes(b'ok')
    except (BrokenPipeError, ConnectionResetError, EOFError):
        pass
    finally:
        window.close()


def main(name, fd):
    with Connection(int(fd)) as connection:
        try:
            window = {'camera': CameraWindow, 'perception': PerceptionWindow, 'mapping': MappingWindow}[
                name
            ]()
            serve(connection, window)
        except Exception as exc:
            print(
                f'Showcase {name} viewer stopped: {exc}. Check desktop libraries, display and '
                'scripts/install_showcase_viewers.sh.',
                file=sys.stderr,
                flush=True,
            )
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main(*sys.argv[1:]))
