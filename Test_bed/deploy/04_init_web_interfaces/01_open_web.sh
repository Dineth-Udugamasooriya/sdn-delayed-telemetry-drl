#!/bin/bash

echo "Opening all Web UIs in your browser..."
echo

open_url() {
    local desc="$1"
    local url="$2"

    echo "🌐 $desc → $url"
    nohup xdg-open "$url" >/dev/null 2>&1 &
}

RYU_IP=$(docker inspect -f '{{range.NetworkSettings.Networks}}{{.IPAddress}}{{end}}' ryu 2>/dev/null || echo "localhost")
open_url "SDN Controller API" "http://${RYU_IP}:8080/sdn/ui"

open_url "Prometheus Targets Page" "http://localhost:9090/targets"

open_url "Grafana Dashboard" "http://localhost:3000"

echo
echo "All UIs are being opened in your default browser."

