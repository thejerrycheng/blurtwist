"""Fast joint-state log for the blur experiments: listens to arm_node's own telemetry (ZMQ PUB, about 100 Hz while a
move runs) next to the server, instead of the GUI websocket's ~8 Hz. Read-only: it sends nothing to the arm.

    python robot/state_log.py --robot NAME --seconds 5      # measure the rate (move the arm meanwhile)

arm_node publishes only while it is in control (a plan loaded / running), so a resting arm gives no records.
Each record is stamped with this PC's clock on arrival: the network and publish delay (about a millisecond on the
lab LAN, not measured here) is inside every timestamp.
"""
import argparse
import threading
import time
from pathlib import Path

import msgpack
import numpy as np
import yaml
import zmq

import os
ROOT = Path(os.environ.get("FRANKA_CTL", Path.home() / "franka_ctl"))     # robot control stack (config/robots.yaml)


class HiLog:
    """Background subscriber. `slice(t0, t1)` returns the records received in that window."""

    def __init__(self, robot: str, addr: str = None, keep: int = 60000):
        if addr is None:
            an = yaml.safe_load((ROOT / "config/robots.yaml").read_text())["robots"][robot]["arm_node"]
            addr = f"tcp://{an['host']}:{an['state_port']}"
        self.addr, self.keep, self.rec, self.lock, self.alive = addr, keep, [], threading.Lock(), True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        s = zmq.Context.instance().socket(zmq.SUB)
        s.setsockopt(zmq.SUBSCRIBE, b"state")
        s.setsockopt(zmq.RCVHWM, 1000)
        s.connect(self.addr)
        while self.alive:
            if s.poll(200):
                _, payload = s.recv_multipart()
                t = time.time()
                m = msgpack.unpackb(payload, raw=False)
                with self.lock:
                    self.rec.append((t, m))
                    del self.rec[:-self.keep]
        s.close(0)

    def slice(self, t0: float, t1: float) -> list:
        with self.lock:
            return [{"t": t, **{k: m.get(k) for k in ("q", "q_cmd", "dq", "s", "state")}} for t, m in self.rec if t0 <= t <= t1]

    def close(self) -> None:
        self.alive = False


def best_log(rec: dict) -> list:
    """The fast log of a trial when it has one, else the websocket log; rows with a joint position only.
    The fast log's position is the measured q when arm_node sends it, else the commanded q_cmd."""
    hi = [dict(r, q=r.get("q") or r.get("q_cmd")) for r in rec.get("log_hi") or []]
    hi = [r for r in hi if r["q"] is not None]
    return hi if len(hi) >= 10 else [r for r in rec.get("log") or [] if r.get("q") is not None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="joe")
    ap.add_argument("--addr", default=None, help="tcp://host:port of the telemetry (default: config/robots.yaml)")
    ap.add_argument("--seconds", type=float, default=5.0)
    a = ap.parse_args()
    h = HiLog(a.robot, a.addr)
    print(f"listening on {h.addr} for {a.seconds:g} s (records arrive only while arm_node is in control)")
    t0 = time.time()
    time.sleep(a.seconds)
    r = h.slice(t0, time.time())
    if len(r) < 2:
        print(f"{len(r)} records: the arm is not in control, or the telemetry port is not reachable from here")
        return
    dt = np.diff([x["t"] for x in r])
    print(f"{len(r)} records, {1 / np.mean(dt):.1f} Hz mean, gap median {1e3 * np.median(dt):.1f} ms, worst {1e3 * dt.max():.1f} ms; fields with data: "
          + ", ".join(k for k in ("q", "q_cmd", "dq", "s", "state") if r[-1].get(k) is not None))


if __name__ == "__main__":
    main()
