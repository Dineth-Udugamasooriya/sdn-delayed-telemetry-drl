#!/usr/bin/env python3
"""Data-plane telemetry for the Containernet switches (runs inside containernet).

OpenFlow cannot see the Linux qdiscs where the queues actually live, so queue
length (backlog), real drops, link capacity and the emulated link delay are
only available here. Every POLL_INTERVAL seconds this collects:

  * per switch port: capacity and netem delay/loss (saved on the port by
    07_init_qos/init_queues.sh), and per queue class the HTB rate/ceil, sent
    bytes/packets, drops, overlimits, backlog and token/borrow state
  * OVS kernel datapath counters (lookups hit/missed/lost, cached flows)
  * every HOST_INTERVAL seconds, the host inventory (name, MAC, IP) of the
    mn.* containers, so the controller can name hosts

and serves it as JSON on /json (read by the controller) and Prometheus text on
/metrics. Python 3.6 standard library only: iproute2 4.15 in this image emits
malformed `tc -j` output and has no JSON for classes, so text is parsed.
"""

import json
import re
import socketserver
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 9102
POLL_INTERVAL = max(0.5, float(sys.argv[2])) if len(sys.argv) > 2 else 5.0
HOST_INTERVAL = 30
SWITCH_PORT = re.compile(r'^s\d+-eth\d+$')

RATE_UNITS = {'bit': 1, 'Kbit': 1e3, 'Mbit': 1e6, 'Gbit': 1e9}
SIZE_UNITS = {'b': 1, 'Kb': 1024, 'Mb': 1024 ** 2, 'Gb': 1024 ** 3}
TIME_UNITS = {'us': 1e-6, 'ms': 1e-3, 's': 1.0}

_snapshot = {'timestamp': 0, 'ports': {}, 'datapath': {}, 'hosts': {}, 'errors': []}
_lock = threading.Lock()

def run(*cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, timeout=10).stdout

def parse_rate(text):
    m = re.match(r'([0-9.]+)([A-Za-z]+)', text)
    return float(m.group(1)) * RATE_UNITS.get(m.group(2), 1) if m else None

def parse_size(text):
    m = re.match(r'([0-9.]+)([A-Za-z]+)', text)
    return int(float(m.group(1)) * SIZE_UNITS.get(m.group(2), 1)) if m else 0

def parse_netem(args):
    """Delay/jitter/loss out of netem arguments like 'limit 1000 delay 100.0ms'."""
    out = {'delay_s': 0.0, 'jitter_s': 0.0, 'loss_ratio': 0.0}
    m = re.search(r'delay ([0-9.]+)(us|ms|s)(?: ([0-9.]+)(us|ms|s))?', args or '')
    if m:
        out['delay_s'] = float(m.group(1)) * TIME_UNITS[m.group(2)]
        if m.group(3):
            out['jitter_s'] = float(m.group(3)) * TIME_UNITS[m.group(4)]
    m = re.search(r'loss (?:random )?([0-9.]+)%', args or '')
    if m:
        out['loss_ratio'] = float(m.group(1)) / 100
    return out

def parse_stats_blocks(text, kind):
    """Split `tc -s qdisc|class show` output into one dict per qdisc/class."""
    blocks = []
    current = None
    for line in text.splitlines():
        if line.startswith(kind + ' '):
            current = {'header': line.strip(), 'sent_bytes': 0, 'sent_packets': 0,
                       'dropped': 0, 'overlimits': 0, 'requeues': 0,
                       'backlog_bytes': 0, 'backlog_packets': 0}
            blocks.append(current)
            continue
        if current is None:
            continue
        m = re.search(r'Sent (\d+) bytes (\d+) pkt \(dropped (\d+), overlimits (\d+) requeues (\d+)\)', line)
        if m:
            current.update(sent_bytes=int(m.group(1)), sent_packets=int(m.group(2)),
                           dropped=int(m.group(3)), overlimits=int(m.group(4)),
                           requeues=int(m.group(5)))
        m = re.search(r'backlog (\S+) (\d+)p', line)
        if m:
            current.update(backlog_bytes=parse_size(m.group(1)),
                           backlog_packets=int(m.group(2)))
        for key in ('lended', 'borrowed', 'giants', 'tokens', 'ctokens'):
            m = re.search(key + r': (-?\d+)', line)
            if m:
                current[key] = int(m.group(1))
    return blocks

def ovs_ports():
    """{port name: other_config dict} for every switch port."""
    raw = run('ovs-vsctl', '--format=json', '--columns=name,other_config', 'list', 'port')
    data = json.loads(raw) if raw else {'data': []}
    ports = {}
    for name, other in data.get('data', []):
        if SWITCH_PORT.match(name):
            ports[name] = dict(other[1]) if other and other[0] == 'map' else {}
    return ports

def collect_port(name, other_config):
    port = {'capacity_bps': None, 'link_netem': other_config.get('link-netem', ''),
            'queues': {}, 'root': None}
    port.update(parse_netem(port['link_netem']))
    if other_config.get('link-rate-bps', '0') not in ('', '0'):
        port['capacity_bps'] = float(other_config['link-rate-bps'])

    for q in parse_stats_blocks(run('tc', '-s', 'qdisc', 'show', 'dev', name), 'qdisc'):
        if ' root ' in q['header']:
            port['root'] = dict(q, kind=q['header'].split()[1])

    for c in parse_stats_blocks(run('tc', '-s', 'class', 'show', 'dev', name), 'class'):
        head = c['header'].split()
        classid = head[2]
        rate = re.search(r' rate (\S+)', c['header'])
        ceil = re.search(r' ceil (\S+)', c['header'])
        c['rate_bps'] = parse_rate(rate.group(1)) if rate else None
        c['ceil_bps'] = parse_rate(ceil.group(1)) if ceil else None
        if classid == '1:fffe':
            if port['capacity_bps'] is None:
                port['capacity_bps'] = c['rate_bps']
            continue
        m = re.match(r'1:([0-9a-f]+)$', classid)
        if m:
            queue_id = int(m.group(1), 16) - 1
            del c['header']
            port['queues'][str(queue_id)] = c
    return port

def collect_datapath():
    out = run('ovs-appctl', 'dpctl/show')
    dp = {}
    m = re.search(r'lookups: hit:(\d+) missed:(\d+) lost:(\d+)', out)
    if m:
        dp.update(lookups_hit=int(m.group(1)), lookups_missed=int(m.group(2)),
                  lookups_lost=int(m.group(3)))
    m = re.search(r'flows: (\d+)', out)
    if m:
        dp['flows'] = int(m.group(1))
    m = re.search(r'masks: hit:(\d+) total:(\d+)', out)
    if m:
        dp.update(masks_hit=int(m.group(1)), masks_total=int(m.group(2)))
    return dp

def collect_hosts():
    hosts = {}
    names = [n for n in run('docker', 'ps', '--format', '{{.Names}}').split() if n.startswith('mn.')]
    for cname in names:
        name = cname[3:]
        links = run('docker', 'exec', cname, 'ip', '-o', 'link', 'show')
        addrs = run('docker', 'exec', cname, 'ip', '-o', '-4', 'addr', 'show')
        ifaces = {}
        for line in links.splitlines():
            m = re.match(r'\d+: ([^:@]+)[@:].*link/ether (\S+)', line)
            if m and m.group(1).startswith(name + '-'):
                ifaces[m.group(1)] = {'mac': m.group(2), 'ip': None}
        for line in addrs.splitlines():
            m = re.match(r'\d+: (\S+)\s+inet (\S+)', line)
            if m and m.group(1) in ifaces:
                ifaces[m.group(1)]['ip'] = m.group(2).split('/')[0]
        hosts[name] = {'interfaces': ifaces}
    return hosts

def collect_loop():
    last_hosts = 0
    while True:
        started = time.time()
        errors = []
        ports = {}
        try:
            for name, other in sorted(ovs_ports().items()):
                try:
                    ports[name] = collect_port(name, other)
                except Exception as e:  # one bad port must not hide the rest
                    errors.append('%s: %s' % (name, e))
        except Exception as e:
            errors.append('ovs ports: %s' % e)
        try:
            datapath = collect_datapath()
        except Exception as e:
            datapath = {}
            errors.append('datapath: %s' % e)
        hosts = _snapshot['hosts']
        if started - last_hosts >= HOST_INTERVAL:
            try:
                hosts = collect_hosts()
                last_hosts = started
            except Exception as e:
                errors.append('hosts: %s' % e)
        with _lock:
            _snapshot.update(timestamp=time.time(), ports=ports, datapath=datapath,
                             hosts=hosts, errors=errors,
                             collect_seconds=time.time() - started)
        time.sleep(max(0.5, POLL_INTERVAL - (time.time() - started)))

def prometheus_text(snap):
    lines = []

    def metric(name, kind, help_text, samples):
        lines.append('# HELP %s %s' % (name, help_text))
        lines.append('# TYPE %s %s' % (name, kind))
        for labels, value in samples:
            if value is None:
                continue
            label = ','.join('%s="%s"' % kv for kv in sorted(labels.items()))
            lines.append('%s{%s} %s' % (name, label, value))

    ports = snap['ports']
    metric('dataplane_port_capacity_bps', 'gauge', 'Egress capacity of the switch port',
           [({'port': p}, v['capacity_bps']) for p, v in ports.items()])
    metric('dataplane_port_delay_seconds', 'gauge', 'Configured (netem) one-way link delay',
           [({'port': p}, v['delay_s']) for p, v in ports.items()])
    metric('dataplane_port_loss_ratio', 'gauge', 'Configured (netem) link loss',
           [({'port': p}, v['loss_ratio']) for p, v in ports.items()])
    queue_fields = [
        ('sent_bytes', 'counter', 'Bytes sent by the queue'),
        ('sent_packets', 'counter', 'Packets sent by the queue'),
        ('dropped', 'counter', 'Packets dropped by the queue'),
        ('overlimits', 'counter', 'Times the queue exceeded its rate'),
        ('backlog_bytes', 'gauge', 'Bytes waiting in the queue'),
        ('backlog_packets', 'gauge', 'Packets waiting in the queue'),
        ('rate_bps', 'gauge', 'Guaranteed (min) rate of the queue'),
        ('ceil_bps', 'gauge', 'Maximum rate of the queue'),
        ('borrowed', 'counter', 'Times the queue borrowed spare bandwidth'),
    ]
    for key, kind, help_text in queue_fields:
        name = 'dataplane_queue_%s%s' % (key, '_total' if kind == 'counter' else '')
        metric(name, kind, help_text,
               [({'port': p, 'queue': q}, c.get(key))
                for p, v in ports.items() for q, c in v['queues'].items()])
    dp = snap['datapath']
    metric('dataplane_datapath_lookups_total', 'counter', 'OVS kernel datapath lookups',
           [({'result': r}, dp.get('lookups_' + r)) for r in ('hit', 'missed', 'lost')])
    metric('dataplane_datapath_flows', 'gauge', 'Flows cached in the OVS kernel datapath',
           [({}, dp.get('flows'))])
    metric('dataplane_host_info', 'gauge', 'Host inventory',
           [({'host': h, 'interface': i, 'mac': d['mac'], 'ip': d['ip'] or ''}, 1)
            for h, v in snap['hosts'].items() for i, d in v['interfaces'].items()])
    metric('dataplane_collect_errors', 'gauge', 'Errors in the last collection',
           [({}, len(snap['errors']))])
    metric('dataplane_collect_timestamp_seconds', 'gauge', 'Time of the last collection',
           [({}, snap['timestamp'])])
    return '\n'.join(lines) + '\n'

class Handler(BaseHTTPRequestHandler):

    def do_GET(self):
        with _lock:
            snap = json.loads(json.dumps(_snapshot))
        if self.path.startswith('/json'):
            body, ctype = json.dumps(snap).encode(), 'application/json'
        elif self.path.startswith('/metrics'):
            body, ctype = prometheus_text(snap).encode(), 'text/plain; version=0.0.4'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

class Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True

if __name__ == '__main__':
    threading.Thread(target=collect_loop, daemon=True).start()
    Server(('0.0.0.0', PORT), Handler).serve_forever()
