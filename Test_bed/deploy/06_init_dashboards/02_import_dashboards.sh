#!/bin/bash

CONFIG_FILE=".grafana_config.json"
DASHBOARD_FOLDER=".dashboards"

USERNAME=$(jq -r '.username' "$CONFIG_FILE")
PASSWORD=$(jq -r '.password' "$CONFIG_FILE")
IP=$(jq -r '.ip' "$CONFIG_FILE")

GRAFANA_URL="http://$USERNAME:$PASSWORD@$IP:3000"

echo "$GRAFANA_URL"

for file in "$DASHBOARD_FOLDER"/*.json; do
  echo "Uploading $file..."

  payload=$(jq -n --argjson dashboard "$(cat "$file")" \
    '{dashboard: $dashboard, overwrite: true}')

  curl -s -H "Content-Type: application/json" \
       -X POST "$GRAFANA_URL/api/dashboards/db" \
       -d "$payload"

  echo "Uploaded $file"
done
