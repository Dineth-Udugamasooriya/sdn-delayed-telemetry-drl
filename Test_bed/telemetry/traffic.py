"""Episodic traffic: the same seeded iperf3 schedule replayed in every episode.

RL-Routing (Chen et al. 2020, Sec. V-C) trains on traffic that repeats each
episode, so the agent revisits states often enough to compare actions: every
host pair sends periodically, each burst lasting N(5, 1) s. Testing uses heavy
traffic the agent has not seen (bursts of N(20, 2) s at a higher rate).

The flows come from traffic/.clientTrafficProfile.yaml, which `make init`
generates: one entry per client and service, each with its own server port, so
two entries never compete for one iperf3 server. Within an entry the bursts are
sequential with a gap, so its port is free again before the next burst.

    traffic = EpisodicTraffic(episode_seconds=100)           # mode='train'
    traffic.start()      # launches the schedule in the background
    traffic.stop()       # kills every iperf3 client it started

    python3 -m telemetry.traffic --show          # print the schedule
    python3 -m telemetry.traffic --run 100       # play one episode

The continuous generator (`make traffic`) must be stopped first.
"""

import argparse
import random
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

PROFILE = Path(__file__).resolve().parent.parent / 'traffic' / '.clientTrafficProfile.yaml'

MODES = {
    # mean / sd of a burst's length (s), gap between bursts (s), rate multiplier
    'train': {'mu': 5.0, 'sigma': 1.0, 'gap': (2.0, 8.0), 'rate': 1.0},
    'heavy': {'mu': 20.0, 'sigma': 2.0, 'gap': (3.0, 10.0), 'rate': 4.0},
}


@dataclass
class Flow:
    client: str          # container, e.g. mn.d1
    server_ip: str
    port: int
    tos: int
    rate: str            # iperf3 -b value, e.g. "256K"
    udp: bool
    start: float         # seconds after the episode starts
    duration: int

    def command(self):
        cmd = ['iperf3', '-c', self.server_ip, '-p', str(self.port), '-t', str(self.duration),
               '-b', self.rate, '--tos', str(self.tos)]
        return cmd + (['-u'] if self.udp else [])


def _rate_bps(text):
    text = str(text).strip()
    scale = {'K': 1e3, 'M': 1e6, 'G': 1e9}.get(text[-1:].upper(), 1)
    return float(text[:-1] if scale != 1 else text) * scale


def _rate_text(bps):
    for unit, scale in (('M', 1e6), ('K', 1e3)):
        if bps >= scale:
            return '%g%s' % (round(bps / scale, 3), unit)
    return '%d' % bps


def load_profile(path=PROFILE):
    try:
        import yaml
    except ImportError:
        raise SystemExit('PyYAML is needed to read %s (pip install pyyaml)' % path)
    if not Path(path).is_file():
        raise FileNotFoundError('%s not found; run `make init` first' % path)
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    entries = []
    for client, items in sorted(data.items()):
        for e in items or []:
            entries.append({'client': client, 'server_ip': e['server-ip'],
                            'port': int(e['server-port'][-1]), 'tos': int(e['tos']),
                            'rate_bps': _rate_bps(e['bandwidth']), 'udp': bool(e['udp'])})
    return entries


def build_schedule(entries, episode_seconds, seed=0, mode='train', rate_scale=1.0,
                   quiet_tail=0.1):
    """Deterministic list of Flows for one episode.

    Each entry starts at a random offset, then alternates bursts of N(mu, sigma)
    seconds (at least 1) with gaps; nothing starts in the final quiet_tail
    fraction of the episode, mirroring the paper's quiet episode end."""
    m = MODES[mode]
    rng = random.Random(seed)
    end = episode_seconds * (1.0 - quiet_tail)
    flows = []
    for e in entries:
        t = rng.uniform(0, m['gap'][1])
        while True:
            duration = max(1, int(round(rng.gauss(m['mu'], m['sigma']))))
            if t + duration > end:
                break
            flows.append(Flow(e['client'], e['server_ip'], e['port'], e['tos'],
                              _rate_text(e['rate_bps'] * m['rate'] * rate_scale), e['udp'],
                              round(t, 2), duration))
            t += duration + 1.0 + rng.uniform(*m['gap'])   # +1 s: server ready again
    return sorted(flows, key=lambda f: (f.start, f.client, f.port))


class EpisodicTraffic(object):

    def __init__(self, episode_seconds, seed=0, mode='train', rate_scale=1.0,
                 vary_per_episode=False, profile=PROFILE, docker='docker'):
        if mode not in MODES:
            raise ValueError('mode must be one of %s' % ', '.join(MODES))
        self.episode_seconds = episode_seconds
        self.seed = seed
        self.mode = mode
        self.rate_scale = rate_scale
        self.vary = vary_per_episode
        self.docker = shutil.which(docker) or docker
        self.entries = load_profile(profile)
        self.clients = sorted({e['client'] for e in self.entries})
        self.episode = -1
        self.schedule = []
        self._thread = None
        self._stop = threading.Event()
        self.launched = 0

    def _exec(self, client, args, detach=False):
        cmd = [self.docker, 'exec'] + (['-d'] if detach else []) + [client] + args
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              timeout=20)

    def check_idle(self):
        """Refuse to run next to the continuous generator (it respawns iperf3)."""
        busy = [c for c in self.clients
                if self._exec(c, ['pgrep', '-f', 'scheduler.sh']).returncode == 0]
        if busy:
            raise RuntimeError('continuous traffic is running in %s; run `make traffic-stop`'
                               % ', '.join(busy))

    def start(self):
        self.stop()
        if self.episode < 0:
            self.check_idle()
        self.episode += 1
        seed = self.seed + self.episode if self.vary else self.seed
        self.schedule = build_schedule(self.entries, self.episode_seconds, seed,
                                       self.mode, self.rate_scale)
        self._stop.clear()
        self.launched = 0
        self._thread = threading.Thread(target=self._play, args=(time.time(),), daemon=True)
        self._thread.start()
        return self

    def _play(self, t0):
        for flow in self.schedule:
            delay = t0 + flow.start - time.time()
            if delay > 0 and self._stop.wait(delay):
                return
            if self._stop.is_set():
                return
            self._exec(flow.client, flow.command(), detach=True)
            self.launched += 1

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        threads = [threading.Thread(target=self._exec, args=(c, ['pkill', '-f', 'iperf3 -c']))
                   for c in self.clients]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def summary(self):
        offered = {}
        for f in self.schedule:
            offered[f.client] = offered.get(f.client, 0.0) + _rate_bps(f.rate) * f.duration
        return {'flows': len(self.schedule), 'mode': self.mode,
                'mean_offered_bps': {c: v / self.episode_seconds for c, v in sorted(offered.items())}}


def main():
    ap = argparse.ArgumentParser(prog='python3 -m telemetry.traffic')
    ap.add_argument('--seconds', type=float, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--mode', choices=sorted(MODES), default='train')
    ap.add_argument('--rate-scale', type=float, default=1.0)
    ap.add_argument('--show', action='store_true', help='print the schedule and exit')
    ap.add_argument('--run', type=float, metavar='SECONDS', help='play the schedule this long')
    args = ap.parse_args()
    if args.show or not args.run:
        flows = build_schedule(load_profile(), args.seconds, args.seed, args.mode, args.rate_scale)
        for f in flows:
            print('%7.2fs  %-7s -> %-10s :%-5d %2ds  %6s%s' % (
                f.start, f.client, f.server_ip, f.port, f.duration, f.rate, ' udp' if f.udp else ''))
        print('%d flows over %.0f s (mode=%s, seed=%d)' % (len(flows), args.seconds, args.mode, args.seed))
        return
    traffic = EpisodicTraffic(args.run, args.seed, args.mode, args.rate_scale).start()
    try:
        time.sleep(args.run)
    finally:
        traffic.stop()
    print('launched %d flows' % traffic.launched)


if __name__ == '__main__':
    main()
