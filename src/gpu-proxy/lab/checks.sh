#!/bin/bash
# GPU lab, small checks: runs checks.cu directly on the card, then through GPU sharing.
#   ./checks.sh                all checks: directly, shared, and shared as before June 2026
#   ./checks.sh customers      can one customer reach another, and do the limits hold?
#   ./checks.sh trace GROUP    one group, shared, with every call the sharing program got
#   PATCHES=my-fix.patch ./checks.sh    the same with a fix that is not in the program yet
# Needs nvcc, g++, make and an NVIDIA card. No root, no downloads.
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
for p in ${PATCHES:-}; do
  echo "With $p"; patch -s -d "$W/src" -p1 <"lab/$p" || exit 1
done
CUDA=${CUDA_HOME:-/usr}; [ -d /usr/local/cuda/include ] && CUDA=${CUDA_HOME:-/usr/local/cuda}
{ make -C "$W/src" daemon CUDA_HOME="$CUDA" && make -C "$W/src" shim &&
  nvcc -O2 --allow-unsupported-compiler -cudart=shared -o "$W/checks" lab/checks.cu &&
  nvcc -O2 --allow-unsupported-compiler -cudart=shared -o "$W/customers" lab/customers.cu; } >"$W/build.log" 2>&1 ||
  { tail -40 "$W/build.log"; exit 1; }
mv "$W/src/build/gpu-proxy-daemon" "$W/gpu-lab-server"
mkdir "$W/guest" && cp "$W/src/build/libdecloud_cuda_shim.so" "$W/guest/libcudart.so.12"

# On WSL the real driver is here; Ubuntu's CUDA package has a copy that can't see the card.
[ -d /usr/lib/wsl/lib ] && export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

run() { # way, command that gets a group name... Prints the checks; the log keeps what went wrong.
  local way=$1 rc=0 g; shift
  echo; echo "== $way"
  for g in ${GROUP:-$("$W/checks" list)}; do
    timeout 120 "$@" "$g" >"$W/out" 2>"$W/err" || rc=1
    [ -s "$W/out" ] || echo "FAIL $g did not finish" >"$W/out"
    cat "$W/out"; cat "$W/out" >>"$W/$way.txt"
    if grep -q '^FAIL' "$W/out"; then
      { grep -v '^\[' "$W/err"; grep -i 'fail\|error\|unknown\|0 params' "$W/err"; } | sort -u | head -5 | cut -c1-200 | sed 's/^/     guest: /'
      # The program's last words before the failure. Only its verbose log has the calls.
      [ -f "$W/server.log" ] && { grep -i 'ERROR' "$W/server.log" | tail -3
        grep -i 'err=[1-9]\|-> [1-9]\|params' "$W/server.log" | tail -6; } | cut -c1-200 | sed 's/^/     host:  /'
    fi
    [ -n "${GROUP:-}" ] && grep -v 'registered function' "$W/server.log" | tail -60
    [ -f "$W/server.log" ] && : >"$W/server.log"
  done
  return $rc
}
new_key() { od -An -tx1 -N32 /dev/urandom | tr -d ' \n'; }
serve() { # server options...
  # Its own process group: the program stops its whole group when it ends.
  # A core limit of 1 byte means no crash dump at all; WSL would write 250 MB for each.
  setsid prlimit --core=1:1 stdbuf -oL "$W/gpu-lab-server" -p $PORT -T 127.0.0.1 "$@" >>"$W/server.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 50); do (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; sleep 0.1; done
}
GUEST=(env LD_LIBRARY_PATH="$W/guest" LD_PRELOAD="$W/guest/libcudart.so.12"
  DECLOUD_GPU_PROXY_TRANSPORT=tcp DECLOUD_GPU_PROXY_HOST=127.0.0.1 DECLOUD_GPU_DEBUG=1
  DECLOUD_GPU_PROXY_PORT=$PORT)
shared() { # way, server options...
  local way=$1; shift
  local key; key=$(new_key)
  (umask 077; echo "$key lab 0 0" >"$W/tokens")
  serve "$@"
  run "$way" "${GUEST[@]}" DECLOUD_GPU_PROXY_TOKEN="$key" "$W/checks"
  local rc=$?
  stop; rm -f "$W/server.log"
  return $rc
}

customers() { # way, server options... Two customers with 1000 MB each, of which the program keeps 400.
  local way=$1 usable=$2; shift 2
  local a b; a=$(new_key); b=$(new_key)
  (umask 077; : >"$W/tokens")
  serve "$@"
  # Like a node does for a new VM: the keys come while the program runs.
  printf '%s customer-a 1048576000 0\n%s customer-b 1048576000 0\n' "$a" "$b" >>"$W/tokens"
  # Only a program that waits for a connection can miss the signal, so let it finish the one above.
  sleep 1
  kill -HUP "$SERVER"
  echo; echo "== $way"
  timeout 240 "${GUEST[@]}" "$W/customers" "$a" "$b" "$usable" 2>"$W/err" | tee "$W/$way.txt"
  local rc=${PIPESTATUS[0]}
  [ "$rc" -gt 1 ] && { echo "FAIL it did not finish ($rc)"; tail -5 "$W/err" | cut -c1-200; }
  grep 'DENIED\|TIMEOUT\|rejected\|ledger' "$W/server.log" | sort | uniq -c | sort -rn | head -8 | cut -c1-200 | sed 's/^/     host:  /'
  stop; rm -f "$W/server.log"
  return "$rc"
}

if [ "${1:-}" = customers ]; then
  customers as-on-nodes 600 -t 1 -i auto; now=$?
  # Without a separate process for each program, the attacks must work. Shows if they can.
  customers no-separation 1000 -t 1 -i threaded
  exit $now
fi
if [ "${1:-}" = trace ]; then
  GROUP=${2:?which group} shared trace -v -t 30 -i auto
  exit
fi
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
