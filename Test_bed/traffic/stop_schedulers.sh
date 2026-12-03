#!/bin/bash

TRAFFIC_PROFILE=".clientTrafficProfile.yaml"

if [[ ! -f "$TRAFFIC_PROFILE" ]]; then
    exit 1
fi

hosts=$(yq eval 'keys' "$TRAFFIC_PROFILE" | sed 's/- //g')

for host in $hosts; do

    docker exec "$host" pkill -f scheduler.sh
    docker exec "$host" pkill -f send_traffic.sh

    docker exec "$host" pkill -f 'iperf3 -c'

done

