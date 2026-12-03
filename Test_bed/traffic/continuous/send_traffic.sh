#!/bin/bash

PHASE="$1"
PROFILE="clientTrafficProfile.yaml"

BURST_PARALLEL=4
BURST_SECONDS=25

if [[ "$PHASE" != "regular" && "$PHASE" != "burst" ]] || [[ ! -f "$PROFILE" ]]; then
  echo "Usage: $0 {regular|burst}"
  exit 1
fi

send_traffic() {
  local target_ip="$1"
  local tos="$2"
  local duration="$3"
  local bandwidth="$4"
  local is_udp="$5"
  local port="$6"
  local streams="${7:-1}"

  if [[ "$is_udp" == "true" ]]; then
    iperf3 -c "$target_ip" -u -b "$bandwidth" -t "$duration" -p "$port" \
      --tos "$tos" -P "$streams" > /dev/null 2>&1
  else
    iperf3 -c "$target_ip" -b "$bandwidth" -t "$duration" -p "$port" \
      --tos "$tos" -P "$streams" > /dev/null 2>&1
  fi
}

entry_count=$(yq e 'length' "$PROFILE")

for ((i = 0; i < entry_count; i++)); do
  base=".[$i]"
  target_ip=$(yq e "$base.server-ip" "$PROFILE")
  tos=$(yq e "$base.tos" "$PROFILE")
  bandwidth=$(yq e "$base.bandwidth" "$PROFILE")
  is_udp=$(yq e "$base.udp" "$PROFILE")
  burstable=$(yq e "$base.burstable" "$PROFILE")
  [[ "$burstable" == "null" ]] && burstable="true"
  mapfile -t ports < <(yq e "$base.server-port[]" "$PROFILE")

  if [[ "$PHASE" == "regular" ]]; then
    (
      port="${ports[1]}"
      while true; do
        send_traffic "$target_ip" "$tos" 86400 "$bandwidth" "$is_udp" "$port"
      done
    ) &
  else  # burst phase
    [[ "$burstable" != "true" ]] && continue

    port="${ports[0]}"
    send_traffic "$target_ip" "$tos" "$BURST_SECONDS" "$bandwidth" "$is_udp" \
      "$port" "$BURST_PARALLEL" &
  fi
done

wait
