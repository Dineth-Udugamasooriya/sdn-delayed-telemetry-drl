#!/bin/bash

iface="$1"

to_bps() {
    local value unit
    value=$(echo "$1" | sed -E 's/^([0-9.]+).*/\1/')
    unit=$(echo "$1" | sed -E 's/^[0-9.]+//')
    case "$unit" in
        Gbit) awk -v v="$value" 'BEGIN { printf "%d", v * 1000000000 }' ;;
        Mbit) awk -v v="$value" 'BEGIN { printf "%d", v * 1000000 }' ;;
        Kbit) awk -v v="$value" 'BEGIN { printf "%d", v * 1000 }' ;;
        bit)  awk -v v="$value" 'BEGIN { printf "%d", v }' ;;
        *)    echo "" ;;
    esac
}

stored() {
    ovs-vsctl --if-exists get port "$iface" "other_config:$1" 2>/dev/null | tr -d '"'
}

link_rate=$(stored link-rate-bps)
link_netem=$(stored link-netem)

root_handle=$(tc qdisc show dev "$iface" | awk '$0 ~ / root / { print $3; exit }')

if [[ -z "$link_rate" && "$root_handle" != "1:" ]]; then
    tclink_rate=$(tc class show dev "$iface" | sed -nE 's/^class htb [0-9]+:[0-9]+ root .* rate ([0-9.]+[A-Za-z]+).*/\1/p' | head -n 1)
    if [[ -n "$tclink_rate" ]]; then
        link_rate=$(to_bps "$tclink_rate")
    fi
    link_netem=$(tc qdisc show dev "$iface" | sed -nE 's/^qdisc netem [0-9]+: (root|parent [0-9a-f]+:[0-9a-f]+) (.*)$/\2/p' | head -n 1)
    ovs-vsctl set port "$iface" other_config:link-rate-bps="${link_rate:-0}" other_config:link-netem="\"$link_netem\""
fi

if [[ -n "$link_rate" && "$link_rate" != "0" ]]; then
    bps=$link_rate
else
    speed=$(ethtool "$iface" 2>/dev/null | grep Speed | awk '{print $2}' | sed 's/Mb\/s//')
    bps=$((speed * 1000000))
fi

min_q0=$((bps / 10)); max_q0=$bps
min_q1=$((bps / 2));  max_q1=$bps
min_q2=$((bps / 8));  max_q2=$((bps / 2))
min_q3=$((bps / 40)); max_q3=$((bps / 8))

old_qos=$(ovs-vsctl get port "$iface" qos)
ovs-vsctl clear port "$iface" qos
if [[ "$old_qos" != "[]" ]]; then
    old_queues=$(ovs-vsctl --if-exists get qos "$old_qos" queues | grep -oE '[0-9a-f-]{36}')
    ovs-vsctl --if-exists destroy qos "$old_qos"
    for queue in $old_queues; do
        ovs-vsctl --if-exists destroy queue "$queue"
    done
fi
if [[ -n "$(tc qdisc show dev "$iface" | awk '$0 ~ / root / && $3 != "1:"')" ]]; then
    tc qdisc del dev "$iface" root 2>/dev/null
fi

ovs-vsctl set port "$iface" qos=@newqos \
  -- --id=@newqos create qos type=linux-htb other-config:max-rate=$bps \
  queues:0=@q0 queues:1=@q1 queues:2=@q2 queues:3=@q3 \
  -- --id=@q0 create queue other-config:min-rate=$min_q0 other-config:max-rate=$max_q0 \
  -- --id=@q1 create queue other-config:min-rate=$min_q1 other-config:max-rate=$max_q1 \
  -- --id=@q2 create queue other-config:min-rate=$min_q2 other-config:max-rate=$max_q2 \
  -- --id=@q3 create queue other-config:min-rate=$min_q3 other-config:max-rate=$max_q3 >/dev/null

BUFFER_TARGET_S=0.75
MIN_BUFFER_PKTS=20
MTU_BITS=$((1500 * 8))

buffer_pkts() {
    local class_bps=$1 pkts
    pkts=$(awk -v r="$class_bps" -v t="$BUFFER_TARGET_S" -v m="$MTU_BITS" \
        'BEGIN { printf "%d", (r * t) / m }')
    [[ $pkts -lt $MIN_BUFFER_PKTS ]] && pkts=$MIN_BUFFER_PKTS
    echo "$pkts"
}

if [[ -n "$link_netem" ]]; then
    for _ in $(seq 1 50); do
        tc class show dev "$iface" | grep -q '^class htb 1:4 ' && break
        sleep 0.1
    done
    netem_args=$(echo "$link_netem" | sed -E 's/(^| )limit [0-9]+//')
    class_max=($max_q0 $max_q1 $max_q2 $max_q3)
    for class in 1 2 3 4; do
        limit=$(buffer_pkts "${class_max[$((class - 1))]}")
        tc qdisc replace dev "$iface" parent 1:$class handle $((class + 10)): \
            netem limit "$limit" $netem_args
    done
fi

echo "  $iface: capacity ${bps} bit/s, netem: ${link_netem:-none}"
