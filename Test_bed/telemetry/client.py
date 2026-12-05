"""Minimal HTTP client for the controller's /sdn API (standard library only)."""

import json
import urllib.error
import urllib.parse
import urllib.request


class SDNError(RuntimeError):
    pass


class SDNClient(object):

    def __init__(self, base_url='http://localhost:8080', timeout=10.0):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout

    def _call(self, path, method='GET', body=None, params=None):
        url = self.base_url + path
        if params:
            url += '?' + urllib.parse.urlencode(params)
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode() or 'null')
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors='replace')
            raise SDNError('%s %s -> %d: %s' % (method, path, e.code, detail)) from None
        except urllib.error.URLError as e:
            raise SDNError('%s %s failed: %s' % (method, path, e.reason)) from None

    def health(self):
        return self._call('/sdn/health')

    def switches(self):
        return self._call('/sdn/switches')['switches']

    def topology(self):
        return self._call('/sdn/topology')

    def state(self, extras=True):
        return self._call('/sdn/state', params=None if extras else {'extras': '0'})

    def state_vector(self, extras=True):
        return self._call('/sdn/state/vector', params=None if extras else {'extras': '0'})

    def flow_stats(self, dpid):
        return self._call('/sdn/stats/flows/%d' % int(dpid))['flows']

    def port_stats(self, dpid):
        return self._call('/sdn/stats/ports/%d' % int(dpid))['ports']

    def push_flow(self, rule):
        return self._call('/sdn/flows', 'POST', rule)

    def delete_flow(self, rule):
        return self._call('/sdn/flows', 'DELETE', rule)

    def paths(self, src=None, dst=None, k=4):
        params = {'k': k}
        if src is not None:
            params.update(src=src, dst=dst)
        return self._call('/sdn/paths', params=params)

    def actions(self):
        return self._call('/sdn/actions')

    def apply(self, kind, **params):
        return self._call('/sdn/actions/%s' % kind, 'POST', params)

    def route(self, src, dst, path, bidirectional=False, **extra):
        return self.apply('route', src=src, dst=dst, path=list(path),
                          bidirectional=bidirectional, **extra)

    def block(self, **params):
        return self.apply('block', **params)

    def queue(self, queue, **params):
        return self.apply('queue', queue=queue, **params)

    def delete_action(self, action_id):
        return self._call('/sdn/actions/%d' % int(action_id), 'DELETE')

    def reset(self, l2=False):
        return self._call('/sdn/reset', 'POST', params={'l2': '1'} if l2 else None)
