"""Trusted local subprocess bridge between the simulator, PyTorch and JAX environments."""

import socket
import subprocess
import sys
from multiprocessing.connection import Connection


class Worker:
    def __init__(self, python, kind, env):
        parent, child = socket.socketpair()
        self.conn = Connection(parent.detach())
        try:
            self.proc = subprocess.Popen(
                [str(python), "-u", "-m", "e3.rpc", kind, str(child.fileno())],
                env=env,
                pass_fds=(child.fileno(),),
            )
        finally:
            child.close()
        self.receive()

    def send(self, method, *args):
        self.conn.send((method, args))

    def receive(self):
        ok, v = self.conn.recv()
        if not ok:
            raise RuntimeError(v)
        return v

    def call(self, method, *args):
        self.send(method, *args)
        return self.receive()

    def close(self):
        try:
            if self.proc.poll() is None:
                self.conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        self.conn.close()
        self.proc.wait()


def serve(kind, fd):
    import traceback

    conn = Connection(fd)
    worker = None
    try:
        if kind in ("cf", "cf_release"):
            from .cf import ContextPolicy

            worker = ContextPolicy(release=kind == "cf_release")
        else:
            from .sim import Simulator

            worker = Simulator(kind)
        conn.send((True, None))
        while True:
            req = conn.recv()
            if req is None:
                break
            method, args = req
            conn.send((True, getattr(worker, method)(*args)))
    except EOFError:
        pass
    except Exception:
        conn.send((False, traceback.format_exc()))
    finally:
        if kind.endswith("_sim") and worker is not None and worker.env is not None:
            worker.env.close()
            worker.env = worker.scene = None
            import gc

            gc.collect()
        conn.close()


if __name__ == "__main__":
    serve(sys.argv[1], int(sys.argv[2]))
