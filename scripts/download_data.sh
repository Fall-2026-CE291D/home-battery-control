#!/usr/bin/env bash
# Download the project data from the GitHub release "data-v2" and unzip into data/.
# The release holds two zips (each under GitHub's 25 MB web-upload limit):
#   data-v2-main.zip  main_2018/, recent_2024_2026/, checks/   (all you need for Steps 1-4)
#   data-v2-raw.zip   raw/                                       (original downloads, only to rebuild)
# Usage: bash scripts/download_data.sh          # main data only
#        bash scripts/download_data.sh --raw    # main + raw
# Requires the GitHub CLI (https://cli.github.com) logged in with access to this repo.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="data-v2"
FILES=("${TAG}-main.zip")
if [[ "${1:-}" == "--raw" ]]; then FILES+=("${TAG}-raw.zip"); fi
mkdir -p data
for f in "${FILES[@]}"; do
  gh release download "$TAG" --pattern "$f" --dir data --clobber
  unzip -o -q "data/$f" -d data
  rm "data/$f"
done
echo "Data ready in data/ ($(ls data | tr '\n' ' '))"
