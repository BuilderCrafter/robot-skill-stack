"""One private local socket and a bounded background sender per desktop process."""

import logging
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import time

from robot_skill_stack.runtime.worker import BoundedWorker

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / '.venv/showcase/bin/python'
LOG = logging.getLogger(__name__)


class ViewerProcess(BoundedWorker):
    def __init__(self, name, period):
        self.name, self.period, self.next_update = name, period, 0.0
        self.child = None
        super().__init__(self._deliver, name='showcase-' + name)

    @property
    def active(self):
        if self._closed:
            return False
        if self.child is not None and self.child.poll() is not None:
            self.close()
            return False
        return True

    def due(self, *, reserve=False):
        now = time.monotonic()
        if not self.active or now < self.next_update:
            return False
        if reserve:  # Poll a source at the display rate even when its publication is unchanged.
            self.next_update = now + self.period
        return True

    def offer(self, make_packet):
        self.next_update = time.monotonic() + self.period
        self.submit(make_packet)

    def _deliver(self, make_packet):
        try:
            self.connection.send(make_packet())
            # At most one packet in flight. A slow window replaces pending work.
            self.connection.recv_bytes()
        except (BrokenPipeError, ConnectionResetError, EOFError):
            self.close()
        except Exception:
            LOG.exception('Disabling the %s showcase viewer', self.name)
            self.close()

    def close(self):
        super().close()
        if self.child is not None and self.child.poll() is None:
            self.child.kill()  # Wakes a sender waiting on a stalled window.

    def _connect(self):
        parent, child = socket.socketpair()
        with parent, child:
            env = os.environ.copy()
            for key in (
                'LD_LIBRARY_PATH',
                'LD_PRELOAD',
                'PYTHONPATH',
                'PYTHONHOME',
                'QT_PLUGIN_PATH',
                'QT_QPA_PLATFORM_PLUGIN_PATH',
            ):
                env.pop(key, None)
            env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            self.child = subprocess.Popen(
                [
                    PYTHON,
                    '-E',
                    '-s',
                    '-m',
                    'robot_skill_stack.visualization.desktop',
                    self.name,
                    str(child.fileno()),
                ],
                cwd=ROOT,
                env=env,
                pass_fds=(child.fileno(),),
            )
            return Connection(parent.detach())

    def _run(self):
        try:
            with self._connect() as self.connection:
                if not self._closed:
                    super()._run()
        except OSError as exc:
            LOG.warning(
                'Cannot start %s viewer (%s). Run scripts/install_showcase_viewers.sh', self.name, exc
            )
        finally:
            self.close()
            if self.child is not None:
                self.child.wait()  # Reap off the simulator thread.
