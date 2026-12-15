#!/usr/bin/env bash
# Download MediaPipe Pose Landmarker models (Apache-2.0) and verify checksums.
set -euo pipefail
MODELS_DIR="$(dirname "$0")/../models"
mkdir -p "$MODELS_DIR" && cd "$MODELS_DIR"

BASE=https://storage.googleapis.com/mediapipe-models/pose_landmarker
# Checksums of the float16 'latest' files as downloaded on 2026-12-15.
# If upstream updates 'latest' these will differ: verify, then update here and in DEVELOPMENT_LOG.md.
declare -A SHA=(
  [lite]=59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a
  [full]=4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad
  [heavy]=64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b
)
for v in lite full heavy; do
  f=pose_landmarker_$v.task
  [ -f "$f" ] || curl -fL --retry 3 -o "$f" "$BASE/pose_landmarker_$v/float16/latest/$f"
  if echo "${SHA[$v]}  $f" | sha256sum -c --quiet -; then
    echo "$f ok"
  else
    echo "WARNING: $f checksum differs from the verified version"
  fi
done
