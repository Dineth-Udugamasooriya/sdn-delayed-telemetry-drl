#!/bin/bash

CONTAINER_NAME="containernet"
EXPORTER="dataplane_exporter.py"
PORT=9102
POLL_INTERVAL="${SDN_POLL_INTERVAL:-5}"
TARGETS_DIR="../01_init_setup/.configs/targets"

docker cp "$EXPORTER" "$CONTAINER_NAME":/tmp/$EXPORTER

docker exec "$CONTAINER_NAME" pkill -f "/tmp/$EXPORTER" 2>/dev/null
sleep 1
docker exec -d "$CONTAINER_NAME" bash -c "python3 /tmp/$EXPORTER $PORT $POLL_INTERVAL > /tmp/dataplane_exporter.log 2>&1"

CONTAINERNET_IP=$(docker inspect -f '{{range.NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$CONTAINER_NAME")
if [[ -z "$CONTAINERNET_IP" ]]; then
  echo "[!] Could not determine the containernet IP."
  exit 1
fi

for _ in $(seq 1 20); do
  if curl -s -m 2 "http://$CONTAINERNET_IP:$PORT/json" | jq -e '.timestamp > 0' >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

snapshot=$(curl -s -m 2 "http://$CONTAINERNET_IP:$PORT/json")
if ! echo "$snapshot" | jq -e '.timestamp > 0' >/dev/null 2>&1; then
  echo "[!] The data-plane exporter did not come up; see /tmp/dataplane_exporter.log in $CONTAINER_NAME."
  exit 1
fi

mkdir -p "$TARGETS_DIR"
jq -n --arg target "$CONTAINERNET_IP:$PORT" \
  '[{targets: [$target], labels: {component: "dataplane"}}]' > "$TARGETS_DIR/sdn-dataplane.json"

echo "Data-plane exporter running on http://$CONTAINERNET_IP:$PORT (/json, /metrics)"
echo "  ports: $(echo "$snapshot" | jq '.ports | length'), hosts: $(echo "$snapshot" | jq '.hosts | length'), errors: $(echo "$snapshot" | jq '.errors | length')"
