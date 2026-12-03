#!/bin/bash

cd "$(dirname "$0")" || exit 0

PLUGIN_DIR="./.grafana-plugins"
PLUGINS=(
  "yesoreyeram-infinity-datasource 4.0.0"
)

mkdir -p "$PLUGIN_DIR"

case "$(uname -m)" in
  x86_64)        arch="amd64" ;;
  aarch64|arm64) arch="arm64" ;;
  *)             arch="" ;;
esac

for entry in "${PLUGINS[@]}"; do
  read -r plugin version <<< "$entry"
  mkdir -p "$PLUGIN_DIR/$plugin"
  installed=$(jq -r '.info.version // empty' "$PLUGIN_DIR/$plugin/plugin.json" 2>/dev/null)

  if [[ "$installed" == "$version" ]]; then
    echo "Grafana plugin $plugin $version already present."
    continue
  fi

  if [[ -z "$arch" ]]; then
    echo "[!] Unsupported architecture $(uname -m); skipping Grafana plugin $plugin."
    continue
  fi

  echo "Downloading Grafana plugin $plugin $version (linux-$arch)..."
  tmp=$(mktemp -d)
  url="https://grafana.com/api/plugins/$plugin/versions/$version/download?os=linux&arch=$arch"

  if curl -fsSL --retry 2 --max-time 120 -o "$tmp/plugin.zip" "$url" \
     && unzip -q "$tmp/plugin.zip" -d "$tmp/unpacked" \
     && [[ -f "$tmp/unpacked/$plugin/plugin.json" ]]; then
    find "$PLUGIN_DIR/$plugin" -mindepth 1 -delete
    cp -a "$tmp/unpacked/$plugin/." "$PLUGIN_DIR/$plugin/"
    echo "Installed Grafana plugin $plugin $version."
  else
    echo "[!] Could not download Grafana plugin $plugin $version from $url"
    echo "    Grafana will start without it; the topology dashboard will be skipped."
  fi
  rm -rf "$tmp"
done

exit 0
