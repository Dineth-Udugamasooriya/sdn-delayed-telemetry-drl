import json
import time
import urllib.request

from ryu.lib import hub

from . import pipeline

class DataplaneClient(object):
    """Polls the data-plane exporter inside containernet
    (08_init_telemetry/dataplane_exporter.py) for what OpenFlow cannot see:
    queue backlog and drops, link capacity and delay, and the host inventory.

    The exporter runs next to the switches, so its address is the peer address
    of their OpenFlow connections; nothing has to be configured.
    """

    PORT = 9102
    POLL_INTERVAL = pipeline.POLL_INTERVAL

    def __init__(self, datapaths, logger):
        self.datapaths = datapaths
        self.logger = logger
        self.snapshot = None
        self.fetched_at = None
        self.last_error = None
        self.queue_rates = {}  # (port name, queue id) -> {'sent_bps', 'drop_pps'}
        self._prev = None
        self._thread = None

    def start(self):
        self._thread = hub.spawn(self._loop)

    def url(self):
        for dp in list(self.datapaths.values()):
            if dp.address:
                return 'http://%s:%d/json' % (dp.address[0], self.PORT)
        return None

    def _loop(self):
        while True:
            url = self.url()
            if url:
                try:
                    with urllib.request.urlopen(url, timeout=3) as resp:
                        snapshot = json.loads(resp.read().decode())
                    self._update_rates(snapshot)
                    self.snapshot = snapshot
                    self.fetched_at = time.time()
                    self.last_error = None
                except Exception as e:
                    if self.last_error is None:
                        self.logger.warning('Data-plane exporter unavailable at %s: %s', url, e)
                    self.last_error = str(e)
            hub.sleep(self.POLL_INTERVAL)

    def _update_rates(self, snapshot):
        prev, self._prev = self._prev, snapshot
        if not prev:
            return
        elapsed = snapshot['timestamp'] - prev['timestamp']
        if elapsed <= 0:
            return
        rates = {}
        for port, data in snapshot.get('ports', {}).items():
            before = prev.get('ports', {}).get(port, {}).get('queues', {})
            for queue_id, q in data.get('queues', {}).items():
                b = before.get(queue_id)
                if b is None or q['sent_bytes'] < b['sent_bytes'] or q['dropped'] < b['dropped']:
                    continue  # new queue or counters reset
                rates[(port, int(queue_id))] = {
                    'sent_bps': (q['sent_bytes'] - b['sent_bytes']) * 8 / elapsed,
                    'drop_pps': (q['dropped'] - b['dropped']) / elapsed,
                    'sent_pps': (q['sent_packets'] - b['sent_packets']) / elapsed,
                }
        self.queue_rates = rates

    def age(self):
        return None if self.fetched_at is None else time.time() - self.fetched_at

    def port(self, name):
        return (self.snapshot or {}).get('ports', {}).get(name)

    def hosts_by_mac(self):
        """mac -> (host name, ip) from the exporter's host inventory."""
        out = {}
        for name, host in (self.snapshot or {}).get('hosts', {}).items():
            for iface in host.get('interfaces', {}).values():
                out[iface['mac']] = (name, iface.get('ip'))
        return out
