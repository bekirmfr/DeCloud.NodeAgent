#!/bin/bash
# GPU lab, small checks: runs checks.cu directly on the card, then through GPU sharing.
#   ./checks.sh          Needs nvcc, gcc, make and an NVIDIA card. No root, no downloads.
# Uses its own copy of the sharing program on 127.0.0.1 with its own name, port, key and
# folder, so a node agent on the same machine neither sees it nor is disturbed by it.
set -uo pipefail
cd "$(dirname "$0")/.."
W=$(mktemp -d /tmp/gpu-lab.XXXXXX)
SERVER=""
stop() { [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null && wait "$SERVER" 2>/dev/null; SERVER=""; }
trap 'stop; rm -rf "$W"' EXIT
trap 'exit 130' INT TERM
PORT=19999

echo "Building"
mkdir "$W/src" && cp -r daemon proto shim stubs Makefile "$W/src/" || exit 1
# The key file has a fixed place that belongs to the node; the lab's copy looks in its own folder.
sed -i "s#/var/lib/decloud/gpu-proxy-tokens#$W/tokens#" "$W/src/daemon/gpu_proxy_daemon.c"
grep -q "$W/tokens" "$W/src/daemon/gpu_proxy_daemon.c" || { echo "The key file path has moved in the program"; exit 1; }
CUDA=${CUDA_HOME:-/usr}; [ -d /usr/local/cuda/include ] && CUDA=${CUDA_HOME:-/usr/local/cuda}
{ make -C "$W/src" daemon CUDA_HOME="$CUDA" && make -C "$W/src" shim &&
  nvcc -O2 --allow-unsupported-compiler -cudart=shared -o "$W/checks" lab/checks.cu; } >"$W/build.log" 2>&1 ||
  { tail -40 "$W/build.log"; exit 1; }
mv "$W/src/build/gpu-proxy-daemon" "$W/gpu-lab-server"
mkdir "$W/guest" && cp "$W/src/build/libdecloud_cuda_shim.so" "$W/guest/libcudart.so.12"

# On WSL the real driver is here; Ubuntu's CUDA package has a copy that can't see the card.
[ -d /usr/lib/wsl/lib ] && export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

run() { # name, command...
  local name=$1; shift
  echo; echo "== $name"
  timeout 300 "$@" 2>"$W/err.log" | tee "$W/$name.txt"
  local rc=${PIPESTATUS[0]}
  grep -q '^DONE' "$W/$name.txt" || { echo "FAIL did not finish (exit $rc)"; tail -5 "$W/err.log"; }
  return "$rc"
}
shared() { # name, server options...
  local name=$1; shift
  local key; key=$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')
  (umask 077; echo "$key lab 0 0" >"$W/tokens")
  "$W/gpu-lab-server" -p $PORT -T 127.0.0.1 "$@" >"$W/server.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 50); do (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; sleep 0.1; done
  run "$name" env LD_LIBRARY_PATH="$W/guest" LD_PRELOAD="$W/guest/libcudart.so.12" \
    DECLOUD_GPU_PROXY_TRANSPORT=tcp DECLOUD_GPU_PROXY_HOST=127.0.0.1 \
    DECLOUD_GPU_PROXY_PORT=$PORT DECLOUD_GPU_PROXY_TOKEN="$key" "$W/checks"
  local rc=$?
  grep -i 'error' "$W/server.log" | sort | uniq -c | sort -rn | head -5
  [ $rc -ne 0 ] && ! grep -q '^DONE' "$W/$name.txt" && tail -5 "$W/server.log"
  stop
  return $rc
}

run direct "$W/checks" || { echo; echo "The direct run must pass first, so there is nothing to compare."; exit 2; }
shared shared -t 30 -i auto; now=$?
# What nodes ran until June 2026: steps were not waited for. Shows if the order checks can fail.
shared before-june -t 0 -i threaded

echo; echo "== Differences from the direct run"
for w in shared before-june; do
  echo "$w: $(grep -c '^PASS' "$W/$w.txt") passed, $(grep -c '^FAIL' "$W/$w.txt") failed"
  grep '^FAIL' "$W/$w.txt" | sed 's/^/  /'
done
exit $now
