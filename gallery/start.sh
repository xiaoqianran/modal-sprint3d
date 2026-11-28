#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
if [ ! -x node_modules/.bin/vite ]; then
  printf '%s\n' 'Install dependencies first: npm install' >&2
  exit 1
fi
export VITE_HF_PROXY=0
exec node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 15173 --strictPort --open
