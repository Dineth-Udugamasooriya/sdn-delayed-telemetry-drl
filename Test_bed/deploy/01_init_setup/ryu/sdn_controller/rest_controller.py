import json
import time

from ryu.app.wsgi import ControllerBase
from ryu.app.wsgi import Response
from ryu.app.wsgi import route

from . import sdn_instance_name

BASE = '/sdn'

STATE_VECTOR_DOC = (
    'RL-Routing state vector (Chen et al., IEEE TNSE 7(4) 2020) of size 6m+2n+11 for m '
    'directed switch links and n switches: f1 link capacity rate, f2 link throughput rate, '
    'f3 link delay, f4 link status, f5 link trust, f6 upward switch throughput, f7 downward '
    'switch throughput, f8 link-to-switch contribution, f9 day-of-week one-hot, f10 '
    'part-of-day one-hot. Unless extras=0, max_utilization, congested_links and '
    'datapath_lookups_lost are appended (6m+2n+14). mask is 0 where a value is missing or stale.')

ENDPOINTS = [
    ('GET',    BASE + '/endpoints',          'List all available API endpoints'),
    ('GET',    BASE + '/health',             'Health check'),
    ('GET',    BASE + '/switches',           'List connected switches'),
    ('GET',    BASE + '/topology',           'Switches, links and hosts as Node Graph nodes/edges'),
    ('POST',   BASE + '/flows',              'Install one OpenFlow rule (ofctl JSON); table_id defaults to the route table (1)'),
    ('DELETE', BASE + '/flows',              'Delete flow rules matching the given rule'),
    ('GET',    BASE + '/state',              'Whole-network state and the RL-Routing vector; ?vector=only, ?extras=0'),
    ('GET',    BASE + '/state/vector',       'Only the RL-Routing vector plus freshness metadata; ?extras=0'),
    ('GET',    BASE + '/state/legacy',       'Same snapshot with the exhaustive per-entity vector; ?vector=only'),
    ('GET',    BASE + '/stats/flows/{dpid}', 'Flow statistics for a switch'),
    ('GET',    BASE + '/stats/ports/{dpid}', 'Port statistics for a switch'),
    ('GET',    '/metrics',                   'Prometheus metrics for the whole network state'),
]

FLOW_EXAMPLE = {
    'dpid': 1, 'priority': 100, 'table_id': 1,
    'match': {'eth_type': 2048, 'ipv4_dst': '10.0.0.2'},
    'actions': [{'type': 'OUTPUT', 'port': 2}],
}

class SDNRestController(ControllerBase):

    def __init__(self, req, link, data, **config):
        super(SDNRestController, self).__init__(req, link, data, **config)
        self.app = data[sdn_instance_name]

    @route('sdn', BASE + '/stats/flows/{dpid}', methods=['GET'])
    def get_flow_stats(self, req, **kwargs):
        dpid = self._parse_dpid(kwargs.get('dpid'))
        if dpid is None:
            return self._error_response(400, 'Invalid dpid')
        if dpid not in self.app.datapaths:
            return self._error_response(404, 'Switch not found')
        return self._json_response(
            {'dpid': dpid, 'flows': self.app.monitor_manager.get_flow_stats(dpid)})

    @route('sdn', BASE + '/stats/ports/{dpid}', methods=['GET'])
    def get_port_stats(self, req, **kwargs):
        dpid = self._parse_dpid(kwargs.get('dpid'))
        if dpid is None:
            return self._error_response(400, 'Invalid dpid')
        if dpid not in self.app.datapaths:
            return self._error_response(404, 'Switch not found')
        return self._json_response(
            {'dpid': dpid, 'ports': self.app.monitor_manager.get_port_stats(dpid)})

    @route('sdn', BASE + '/switches', methods=['GET'])
    def list_switches(self, req, **kwargs):
        return self._json_response({'switches': [
            {'dpid': dpid, 'dpid_hex': '%016x' % dpid} for dpid in self.app.datapaths]})

    @route('sdn', BASE + '/topology', methods=['GET'])
    def get_topology(self, req, **kwargs):
        try:
            graph = self.app.topology_manager.build_graph()
        except Exception as e:
            self.app.logger.exception('Failed to build topology graph')
            return self._error_response(500, 'Topology unavailable: %s' % e)
        return self._json_response(graph)

    @route('sdn', BASE + '/flows', methods=['POST'])
    def post_flow(self, req, **kwargs):
        return self._flow_request(req, delete=False)

    @route('sdn', BASE + '/flows', methods=['DELETE'])
    def delete_flow(self, req, **kwargs):
        return self._flow_request(req, delete=True)

    def _flow_request(self, req, delete):
        try:
            body = req.json if req.body else {}
        except ValueError:
            return self._error_response(400, 'Invalid JSON')
        if not isinstance(body, dict):
            return self._error_response(400, 'Expected a flow rule object')
        try:
            result = self.app.push_flow(body, delete=delete)
        except Exception as e:
            self.app.logger.exception('Flow rule push failed')
            return self._error_response(500, 'Flow push failed: %s' % e)
        if 'error' in result:
            return self._error_response(400, result['error'])
        return self._json_response(result)

    def _build_state(self, req, legacy=False):
        state = self.app.state_manager.build_state(
            include_extras=req.params.get('extras') != '0')
        if legacy:
            state['vector'] = self.app.state_manager.legacy_vector(state)
        return state

    @route('sdn', BASE + '/state', methods=['GET'])
    def get_state(self, req, **kwargs):
        try:
            state = self._build_state(req)
        except Exception as e:
            self.app.logger.exception('Failed to build network state')
            return self._error_response(500, 'State unavailable: %s' % e)
        if req.params.get('vector') == 'only':
            state = {'timestamp': state['timestamp'], 'vector': state['vector']}
        return self._json_response(state)

    @route('sdn', BASE + '/state/vector', methods=['GET'])
    def get_state_vector(self, req, **kwargs):
        try:
            state = self._build_state(req)
        except Exception as e:
            self.app.logger.exception('Failed to build network state')
            return self._error_response(500, 'State unavailable: %s' % e)
        return self._json_response({
            'schema_version': state['schema_version'],
            'timestamp': state['timestamp'],
            'sources': state['sources'],
            'vector': state['vector'],
        })

    @route('sdn', BASE + '/state/legacy', methods=['GET'])
    def get_state_legacy(self, req, **kwargs):
        try:
            state = self._build_state(req, legacy=True)
        except Exception as e:
            self.app.logger.exception('Failed to build legacy network state')
            return self._error_response(500, 'State unavailable: %s' % e)
        if req.params.get('vector') == 'only':
            state = {'timestamp': state['timestamp'], 'vector': state['vector']}
        return self._json_response(state)

    @route('sdn', '/metrics', methods=['GET'])
    def get_metrics(self, req, **kwargs):
        try:
            text = self.app.state_manager.prometheus_text()
        except Exception as e:
            self.app.logger.exception('Failed to render metrics')
            return self._error_response(500, 'Metrics unavailable: %s' % e)
        return Response(content_type='text/plain', charset='utf-8', text=text)

    @route('sdn', BASE + '/health', methods=['GET'])
    def health_check(self, req, **kwargs):
        return self._json_response({
            'status': 'ok',
            'switches': len(self.app.datapaths),
            'timestamp': time.time(),
        })

    @route('sdn', BASE + '/endpoints', methods=['GET'])
    def list_endpoints(self, req, **kwargs):
        return self._json_response({'endpoints': [
            {'method': m, 'path': p, 'description': d} for m, p, d in ENDPOINTS]})

    @route('sdn', BASE + '/openapi', methods=['GET'])
    def openapi_spec(self, req, **kwargs):
        json_ok = {'description': 'OK',
                   'content': {'application/json': {'schema': {'type': 'object'}}}}
        extras = {'name': 'extras', 'in': 'query', 'required': False,
                  'schema': {'type': 'string', 'enum': ['0']}}
        only = {'name': 'vector', 'in': 'query', 'required': False,
                'schema': {'type': 'string', 'enum': ['only']}}
        dpid = {'name': 'dpid', 'in': 'path', 'required': True, 'schema': {'type': 'integer'}}
        flow_body = {'required': True, 'content': {'application/json': {
            'schema': {'type': 'object'}, 'example': FLOW_EXAMPLE}}}

        paths = {}
        for method, path, summary in ENDPOINTS:
            op = {'summary': summary, 'responses': {'200': json_ok}}
            if path.endswith('{dpid}'):
                op['parameters'] = [dpid]
            elif path in (BASE + '/state', BASE + '/state/legacy'):
                op['parameters'] = [only, extras]
            elif path == BASE + '/state/vector':
                op['parameters'] = [extras]
            if path.startswith(BASE + '/state'):
                op['description'] = STATE_VECTOR_DOC
            if path == BASE + '/flows':
                op['requestBody'] = flow_body
            paths.setdefault(path, {})[method.lower()] = op

        return self._json_response({
            'openapi': '3.0.3',
            'info': {'title': 'SDN Controller API',
                     'description': 'Telemetry and routing API of the Ryu test-bed controller',
                     'version': '2.0.0'},
            'paths': paths,
        })

    @route('sdn', BASE + '/ui', methods=['GET'])
    def swagger_ui(self, req, **kwargs):
        html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>SDN Controller API</title>
    <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css">
    <style>body { margin: 0; background: #fafafa; }</style>
</head>
<body>
    <div id="swagger-ui"></div>
    <script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
    <script>
        SwaggerUIBundle({
            url: window.location.origin + "/sdn/openapi",
            dom_id: "#swagger-ui",
            presets: [SwaggerUIBundle.presets.apis, SwaggerUIBundle.SwaggerUIStandalonePreset],
            layout: "BaseLayout",
            deepLinking: true,
            defaultModelsExpandDepth: -1,
        });
    </script>
</body>
</html>'''
        return Response(content_type='text/html', text=html)

    @staticmethod
    def _parse_dpid(dpid_str):
        try:
            return int(dpid_str)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _json_response(data, status=200):
        return Response(content_type='application/json',
                        text=json.dumps(data, default=str), status=status)

    @staticmethod
    def _error_response(status, message):
        return Response(content_type='application/json',
                        text=json.dumps({'error': message}), status=status)
