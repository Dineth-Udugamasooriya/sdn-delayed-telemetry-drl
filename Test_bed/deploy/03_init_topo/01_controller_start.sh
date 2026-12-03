#!/bin/bash

CONTAINER_NAME="ryu"
RYU_APP_NAME="sdn_controller.sdn_app"
LOG_FILE="/tmp/ryu_manager.log"

docker exec $CONTAINER_NAME bash -c "cp -rT /opt/ryu/ryu/app/sdn_controller /usr/local/lib/python3.9/site-packages/ryu/app/sdn_controller 2>/dev/null"

docker exec -d $CONTAINER_NAME bash -c "ryu-manager --verbose --observe-links --ofp-tcp-listen-port 6653 --wsapi-port 8080 ryu.topology.switches ryu.app.$RYU_APP_NAME > $LOG_FILE 2>&1"

RYU_IP=$(docker inspect -f '{{range.NetworkSettings.Networks}}{{.IPAddress}}{{end}}' $CONTAINER_NAME)
TARGETS_DIR="../01_init_setup/.configs/targets"
if [[ -n "$RYU_IP" ]]; then
    mkdir -p "$TARGETS_DIR"
    echo "[{\"targets\": [\"$RYU_IP:8080\"], \"labels\": {\"component\": \"controller\"}}]" > "$TARGETS_DIR/sdn-controller.json"
fi

echo "Started ryu-manager for $RYU_APP_NAME in container $CONTAINER_NAME. Logs are being saved to $LOG_FILE inside the container."
