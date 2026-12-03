#!/bin/bash

CONTAINER_NAME="containernet"
MODE=$(docker exec ryu printenv SDN_LOOP_PREVENTION 2>/dev/null | tr -d '\r\n')
MODE=${MODE:-controller}

if [[ "$MODE" != "stp" ]]; then
    echo "Loop prevention is '$MODE'; skipping OVS spanning tree."
    exit 0
fi

bridges=$(docker exec "$CONTAINER_NAME" ovs-vsctl list-br 2>/dev/null)
if [[ -z "$bridges" ]]; then
    echo "[!] No OVS bridges found; is the topology up?"
    exit 1
fi

echo "Enabling 802.1D spanning tree on: $(echo "$bridges" | tr '\n' ' ')"
for br in $bridges; do
    docker exec "$CONTAINER_NAME" ovs-vsctl set bridge "$br" stp_enable=true
done

echo "Waiting for spanning tree to converge (this takes ~30-50s)..."
for _ in $(seq 1 60); do
    sleep 5
    pending=0
    for br in $bridges; do
        state=$(docker exec "$CONTAINER_NAME" ovs-vsctl get bridge "$br" status 2>/dev/null)
        [[ "$state" == *stp_designated_root* ]] || pending=$((pending + 1))
    done
    [[ $pending -eq 0 ]] && break
done

echo "Spanning tree state:"
for br in $bridges; do
    blocked=$(docker exec "$CONTAINER_NAME" sh -c \
        "ovs-ofctl -O OpenFlow13 show $br 2>/dev/null | grep -c STP_BLOCK")
    echo "  $br: ${blocked:-0} port(s) blocked by STP"
done
