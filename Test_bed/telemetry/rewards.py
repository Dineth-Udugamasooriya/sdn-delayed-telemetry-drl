"""Reward functions for SDNEnv. Each is called as reward(env, obs) after a step.

    max_utilization_reward   -max trunk-link utilization (0 is best)
    PaperReward              RL-Routing's r = r1 + r2 in [0, 2] (Chen et al. 2020, Eq. 15-20)

Both read the network as it is now (the controller's live counters), not the
delayed observation the agent was given.
"""

import math


def max_utilization_reward(env, obs):
    """-max link utilization of the true network state (0 is best).

    When the controller has no utilization (link capacities not known yet),
    the step scores -1 instead of a misleading perfect 0."""
    i = obs.names.index('global.max_utilization')
    if not obs.true_mask[i]:
        return -1.0
    return -obs.true_values[i]


def _avgif(values):
    """Average that ignores zeros (the paper's AVGIF): idle paths do not count."""
    nonzero = [v for v in values if v > 0]
    return sum(nonzero) / len(nonzero) if nonzero else 0.0


class PaperReward(object):
    """r = r1 + r2 for the paths the agent currently has installed.

    r1 = phi * AVGIF(tx(p) / bw(p)) over upward paths (source -> destination)
         + (1 - phi) * the same over downward paths (destination -> source),
         where tx(p) is the rate of that pair's route rule and bw(p) the
         path's bottleneck capacity.
    r2 = exp(-(rho * sum of upward path delays + (1 - rho) * downward) / delay_scale),
         delays in seconds from the per-link delay estimate.

    phi = rho = 0.5 as in the paper. delay_scale is ours: the paper does not
    give a unit, and with long-haul links of 50-110 ms summed over every
    destination, seconds would push r2 towards 0."""

    def __init__(self, phi=0.5, rho=0.5, delay_scale=1.0):
        self.phi, self.rho, self.delay_scale = phi, rho, delay_scale
        self.last = {}

    def __call__(self, env, obs):
        state = env.client.state(extras=False)
        links = {l['id']: l for l in state.get('links', [])}
        flows = {}

        def rule_bps(switch, src_ip, dst_ip):
            dpid = int(switch[1:])
            if dpid not in flows:
                flows[dpid] = env.client.flow_stats(dpid)
            for f in flows[dpid]:
                m = f.get('match', {})
                if (f.get('table_id') == 1 and m.get('ipv4_src') == src_ip
                        and m.get('ipv4_dst') == dst_ip):
                    return f.get('bps') or 0.0
            return 0.0

        def path_stats(path):
            hops = [links.get('%s->%s' % e) or {} for e in zip(path, path[1:])]
            caps = [h.get('capacity_bps') for h in hops if h.get('capacity_bps')]
            delay = sum((h.get('est_delay_s') if h.get('est_delay_s') is not None
                         else h.get('configured_delay_s')) or 0.0 for h in hops)
            return (min(caps) if caps else None), delay

        up_rates, down_rates, up_delay, down_delay = [], [], 0.0, 0.0
        for (src, dst), path in sorted(env.actions.current.items()):
            src_ip, dst_ip = env.actions.ips.get((src, dst), (None, None))
            if len(path) < 2 or not src_ip or not dst_ip:
                continue
            bw, delay = path_stats(path)
            back_bw, back_delay = path_stats(path[::-1])
            up_delay += delay
            down_delay += back_delay
            if bw:
                up_rates.append(rule_bps(path[0], src_ip, dst_ip) / bw)
            if back_bw:
                # Received at the source: the reverse route's rule on the source switch.
                down_rates.append(rule_bps(path[0], dst_ip, src_ip) / back_bw)

        r1 = self.phi * _avgif(up_rates) + (1 - self.phi) * _avgif(down_rates)
        r2 = math.exp(-(self.rho * up_delay + (1 - self.rho) * down_delay) / self.delay_scale)
        self.last = {'r1': r1, 'r2': r2, 'up_delay_s': up_delay, 'down_delay_s': down_delay,
                     'paths': len(env.actions.current)}
        return r1 + r2


REWARDS = {'maxutil': max_utilization_reward, 'paper': PaperReward}


def make_reward(spec):
    """'maxutil', 'paper', or a callable reward(env, obs)."""
    if callable(spec):
        return spec
    if spec not in REWARDS:
        raise ValueError('reward must be one of %s or a callable' % ', '.join(REWARDS))
    r = REWARDS[spec]
    return r() if isinstance(r, type) else r
