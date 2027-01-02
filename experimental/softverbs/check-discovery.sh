#!/bin/sh
set -eu

demo_only=0
if [ "$1" = --demo ]; then
    demo_only=1
    shift
fi
smoke=$1
library=$2
asan_runtime=$3
memory_smoke=${4-}
queue_smoke=${5-}
write_smoke=${6-}
send_smoke=${7-}
preload=${asan_runtime:+$asan_runtime:}$library
unset LD_PRELOAD LD_LIBRARY_PATH LD_AUDIT LD_DEBUG LD_DEBUG_OUTPUT

check_native() {
    label=$1
    shift
    status=0
    output=$(timeout --kill-after=2s 10s env LD_PRELOAD="$asan_runtime" "$@" 2>&1) || status=$?
    printf '%s (exit %s) %s\n' "$label" "$status" "$output"
    case "$status" in
        77)
            if ! printf '%s\n' "$output" | grep -Eq '^softverbs0 absent \([0-9]+ RDMA devices\)$' ||
                [ "$(printf '%s\n' "$output" | wc -l)" -ne 1 ]; then
                exit 1
            fi
            ;;
        78)
            [ "$output" = 'RDMA kernel support unavailable (ENOSYS)' ] || exit 1
            ;;
        *)
            exit 1
            ;;
    esac
}

check_demo() {
    check_native 'Native demo' "$1" --demo
    status=0
    output=$(timeout --kill-after=2s 10s env LD_PRELOAD="$preload" "$1" --demo 2>&1) || status=$?
    printf 'Preloaded demo (exit %s) %s\n' "$status" "$output"
    [ "$status" -eq 0 ] && [ "$output" = 'softverbs0 port 1 active
WRITE verified bytes 3-7 at B offsets 11-15 (sender completion only)
SEND/RECV verified 6- and 5-byte messages and completion IDs' ]
}

if [ "$demo_only" -eq 1 ]; then
    check_demo "$smoke"
    exit
fi

check_native Native "$smoke"

status=0
output=$(timeout --kill-after=2s 10s env LD_PRELOAD="$preload" "$smoke" 2>&1) ||
    status=$?
printf 'Preloaded (exit %s) %s\n' "$status" "$output"
[ "$status" -eq 0 ] && [ "$output" = 'softverbs0 port 1 active (discovery checks passed)' ] || exit 1

if [ -n "$memory_smoke" ]; then
    status=0
    output=$(timeout --kill-after=2s 10s env LD_PRELOAD="$preload" "$memory_smoke" 2>&1) || status=$?
    printf 'Memory (exit %s) %s\n' "$status" "$output"
    [ "$status" -eq 0 ] && [ "$output" = 'softverbs0 protection domain and memory registration checks passed' ] ||
        exit 1
fi

if [ -n "$queue_smoke" ]; then
    status=0
    output=$(timeout --kill-after=2s 10s env LD_PRELOAD="$preload" "$queue_smoke" 2>&1) || status=$?
    printf 'Queues (exit %s) %s\n' "$status" "$output"
    [ "$status" -eq 0 ] && [ "$output" = 'softverbs0 completion queue and RC setup checks passed' ] ||
        exit 1
fi

if [ -n "$write_smoke" ]; then
    status=0
    output=$(timeout --kill-after=2s 10s env LD_PRELOAD="$preload" "$write_smoke" 2>&1) || status=$?
    printf 'WRITE (exit %s) %s\n' "$status" "$output"
    [ "$status" -eq 0 ] && [ "$output" = 'softverbs0 RDMA WRITE and completion checks passed' ] ||
        exit 1
fi

if [ -n "$send_smoke" ]; then
    status=0
    output=$(timeout --kill-after=2s 10s env LD_PRELOAD="$preload" "$send_smoke" 2>&1) || status=$?
    printf 'SEND (exit %s) %s\n' "$status" "$output"
    [ "$status" -eq 0 ] && [ "$output" = 'softverbs0 SEND and receive matching checks passed' ] ||
        exit 1
    check_demo "$send_smoke"
fi
