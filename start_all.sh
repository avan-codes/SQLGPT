#!/usr/bin/env bash
# Start all three SQLGPT backends (10M / 15M / 30M).
# Each must have its requirements installed first.
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

start_backend() {
  local name=$1
  local port=$2
  echo "=== Starting $name on port $port ==="
  (cd "$DIR/$name" && nohup python app.py > "../${name}.log" 2>&1 &)
  echo $! > "../${name}.pid"
  echo "$name started (pid $(cat "../${name}.pid"))"
}

start_backend sqlgpt-10m 8010
start_backend sqlgpt-15m 8015
start_backend sqlgpt-30m 8030

echo ""
echo "All backends launching. Logs:"
echo "  tail -f backends/sqlgpt-10m.log"
echo "  tail -f backends/sqlgpt-15m.log"
echo "  tail -f backends/sqlgpt-30m.log"
echo ""
echo "Stop all with: pkill -f 'uvicorn.run|python app.py' or kill $(cat backends/*.pid)
