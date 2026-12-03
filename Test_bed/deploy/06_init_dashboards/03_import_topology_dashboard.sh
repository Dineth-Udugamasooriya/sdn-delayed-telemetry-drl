#!/bin/bash

CONFIG_FILE=".grafana_config.json"
DASHBOARD_TEMPLATE=".topology_dashboard.json"
PLUGIN_ID="yesoreyeram-infinity-datasource"
DS_UID="sdn-infinity"
DS_NAME="SDN Controller"

USERNAME=$(jq -r '.username' "$CONFIG_FILE")
PASSWORD=$(jq -r '.password' "$CONFIG_FILE")
IP=$(jq -r '.ip' "$CONFIG_FILE")
GRAFANA_URL="http://$IP:3000"
AUTH="$USERNAME:$PASSWORD"

if [[ ! -f "$DASHBOARD_TEMPLATE" ]]; then
  echo "[!] $DASHBOARD_TEMPLATE not found; skipping the topology dashboard."
  exit 1
fi

status=$(curl -s -o /dev/null -w '%{http_code}' -u "$AUTH" "$GRAFANA_URL/api/plugins/$PLUGIN_ID/settings")
if [[ "$status" != "200" ]]; then
  echo "[!] Grafana plugin $PLUGIN_ID is not loaded (HTTP $status); skipping the topology dashboard."
  echo "    Check deploy/01_init_setup/.grafana-plugins/ and re-run 01_init_setup/fetch_grafana_plugins.sh."
  exit 1
fi

status=$(curl -s -o /dev/null -w '%{http_code}' -u "$AUTH" "$GRAFANA_URL/api/datasources/uid/$DS_UID")
if [[ "$status" == "200" ]]; then
  echo "Datasource '$DS_NAME' ($DS_UID) already exists."
else
  payload=$(jq -n --arg name "$DS_NAME" --arg type "$PLUGIN_ID" --arg uid "$DS_UID" \
    '{name: $name, type: $type, uid: $uid, access: "proxy", isDefault: false, jsonData: {}}')
  response=$(curl -s -u "$AUTH" -H "Content-Type: application/json" \
    -X POST "$GRAFANA_URL/api/datasources" -d "$payload")
  if ! echo "$response" | jq -e '.datasource.uid' >/dev/null 2>&1; then
    echo "[!] Could not create datasource '$DS_NAME': $response"
    exit 1
  fi
  echo "Created datasource '$DS_NAME' ($DS_UID)."
fi

RYU_IP=$(docker inspect -f '{{range.NetworkSettings.Networks}}{{.IPAddress}}{{end}}' ryu)
if [[ -z "$RYU_IP" ]]; then
  echo "[!] Could not determine the Ryu controller IP; skipping the topology dashboard."
  exit 1
fi
RYU_URL="http://$RYU_IP:8080"

if docker exec grafana wget -q -T 5 -O /dev/null "$RYU_URL/sdn/topology"; then
  echo "Grafana can reach $RYU_URL/sdn/topology"
else
  echo "[!] Grafana cannot reach $RYU_URL/sdn/topology yet; the dashboard is imported anyway."
fi

payload=$(sed "s|__RYU_URL__|$RYU_URL|g" "$DASHBOARD_TEMPLATE" \
  | jq '{dashboard: ., overwrite: true}')
response=$(curl -s -u "$AUTH" -H "Content-Type: application/json" \
  -X POST "$GRAFANA_URL/api/dashboards/db" -d "$payload")
if ! echo "$response" | jq -e '.status == "success"' >/dev/null 2>&1; then
  echo "[!] Could not import the topology dashboard: $response"
  exit 1
fi

echo "Imported topology dashboard: http://localhost:3000$(echo "$response" | jq -r '.url')"
