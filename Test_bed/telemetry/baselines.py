"""Baseline routing policies on SDNEnv, to compare against the agent.

    ospf          fewest hops: every pair on its shortest path (action 0)
    least-loaded  Dijkstra over link load each step (RL-Routing's LL baseline),
                  from the agent's own delayed observation, so it suffers the
                  same telemetry delay the agent does
    random        a uniformly random valid action each step

    python3 -m telemetry.baselines --policy ospf least-loaded --episodes 3 \\
        --action-space source --source s1 --reward paper --traffic train \\
        --telemetry constant_delay --csv baselines.csv
"""

import argparse
import csv
import heapq
import random
import re
import time

LINK = re.compile(r'^f2\.throughput_rate\[(\S+)->(\S+)\]$')


def link_costs(obs, use_true=False, hop_cost=1e-3):
    """{switch: {neighbour: cost}} from f2 (load rate of each link).

    Links the observation hides (mask 0) cost the mean of the visible ones.
    hop_cost breaks ties between idle paths in favour of fewer hops."""
    values = obs.true_values if use_true else obs.values
    mask = obs.true_mask if use_true else obs.mask
    load, unknown = {}, []
    for i, name in enumerate(obs.names):
        m = LINK.match(name)
        if not m:
            continue
        if mask[i] and values[i] is not None:
            load[m.groups()] = max(0.0, float(values[i]))
        else:
            unknown.append(m.groups())
    fill = sum(load.values()) / len(load) if load else 0.0
    graph = {}
    for (a, b) in list(load) + unknown:
        graph.setdefault(a, {})[b] = load.get((a, b), fill) + hop_cost
    return graph


def dijkstra(graph, src, dst):
    best, queue = {src: 0.0}, [(0.0, src, [src])]
    while queue:
        cost, node, path = heapq.heappop(queue)
        if node == dst:
            return path
        if cost > best.get(node, float('inf')):
            continue
        for nxt, w in sorted(graph.get(node, {}).items()):
            c = cost + w
            if c < best.get(nxt, float('inf')):
                best[nxt] = c
                heapq.heappush(queue, (c, nxt, path + [nxt]))
    return None


class OSPF(object):
    name = 'ospf'

    def act(self, env, obs):
        return 0


class Random(object):
    name = 'random'

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, env, obs):
        return self.rng.choice([i for i, v in enumerate(env.valid_actions()) if v])


class LeastLoaded(object):
    """Returns explicit routes; a pair whose switches the graph cannot connect
    keeps its shortest candidate path."""
    name = 'least-loaded'

    def __init__(self, use_true=False, hop_cost=1e-3):
        self.use_true, self.hop_cost = use_true, hop_cost

    def act(self, env, obs):
        graph = link_costs(obs, self.use_true, self.hop_cost)
        routes = {}
        for (src, dst), options in zip(env.actions.pairs, env.actions.paths):
            path = dijkstra(graph, options[0][0], options[0][-1])
            routes[(src, dst)] = path or options[0]
        return routes


POLICIES = {'ospf': OSPF, 'least-loaded': LeastLoaded, 'random': Random}


def run_episode(env, policy):
    """One episode; returns per-step rows."""
    env.reset()
    rows = []
    while True:
        choice = policy.act(env, env.last_obs)
        if isinstance(choice, dict):
            _, reward, done, info = env.step_routes(choice, label=policy.name)
        else:
            _, reward, done, info = env.step(choice)
        row = {'policy': policy.name, 'step': env.t, 'reward': reward,
               'observed': info['observed'], 'mean_age': info['mean_age']}
        row.update(info.get('reward_parts') or {})
        mu = env.last_obs.names.index('global.max_utilization')
        row['max_utilization'] = env.last_obs.true_values[mu]
        rows.append(row)
        if done:
            return rows


def main():
    from .env import SDNEnv, presets

    ap = argparse.ArgumentParser(prog='python3 -m telemetry.baselines')
    ap.add_argument('--policy', nargs='+', choices=sorted(POLICIES), default=['ospf', 'least-loaded'])
    ap.add_argument('--episodes', type=int, default=1)
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--step-seconds', type=float, help='default: the controller poll interval')
    ap.add_argument('--telemetry', default='ideal', help='preset (%s) or file' % ', '.join(presets()))
    ap.add_argument('--action-space', choices=['pairs', 'source'], default='source')
    ap.add_argument('--source', default='s1')
    ap.add_argument('--h', type=int, default=8)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--reward', choices=['maxutil', 'paper'], default='paper')
    ap.add_argument('--traffic', choices=['train', 'heavy'], help='episodic traffic (default: none)')
    ap.add_argument('--traffic-seed', type=int, default=0)
    ap.add_argument('--rate-scale', type=float, default=1.0)
    ap.add_argument('--ll-true', action='store_true', help='Least Loaded sees undelayed telemetry')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--url')
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--csv', help='write every step to this file')
    args = ap.parse_args()

    env = SDNEnv(url=args.url, telemetry=args.telemetry, k=args.k, max_steps=args.steps,
                 step_seconds=args.step_seconds, reward=args.reward, synthetic=args.synthetic,
                 action_space=args.action_space, source=args.source, h=args.h,
                 traffic=args.traffic, traffic_seed=args.traffic_seed, rate_scale=args.rate_scale)
    rows = []
    try:
        for name in args.policy:
            policy = (LeastLoaded(use_true=args.ll_true) if name == 'least-loaded'
                      else Random(args.seed) if name == 'random' else OSPF())
            for episode in range(args.episodes):
                t0 = time.time()
                ep = run_episode(env, policy)
                for r in ep:
                    r['episode'] = episode
                rows += ep
                total = sum(r['reward'] for r in ep)
                peak = max(r['max_utilization'] for r in ep)
                print('%-13s episode %d  reward %.3f  mean %.3f  peak util %.3f  (%.0fs)'
                      % (name, episode + 1, total, total / len(ep), peak, time.time() - t0))
    finally:
        env.close()
    if args.csv and rows:
        keys = sorted({k for r in rows for k in r})
        with open(args.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print('wrote %d rows to %s' % (len(rows), args.csv))


if __name__ == '__main__':
    main()
