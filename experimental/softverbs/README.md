# SoftVerbs

This Linux CPU experiment exposes one synthetic InfiniBand device,
`softverbs0`, through `LD_PRELOAD`. It implements device enumeration,
open and close, device, port and GID queries, protection domains (PDs),
host memory regions (MRs), completion queues (CQs), and plain RDMA WRITE
and SEND/RECV between Reliable Connection (RC) queue pairs (QPs). Port 1 is active with
GID index 0 (`fe80::1`).

## Build and run

Use x86-64 Linux with GCC, GNU Make, GNU binutils, GNU coreutils
(`mktemp` and `timeout`), and the system libibverbs development package
(`libibverbs-dev` on Debian and Ubuntu). The sanitizer target also needs
the GCC AddressSanitizer and UndefinedBehaviorSanitizer runtimes. The
checks run without an RDMA NIC or root privileges. Run from this directory.

```sh
build_dir=$(mktemp -d)
make BUILD_DIR="$build_dir/strict" demo
make BUILD_DIR="$build_dir/strict" check
make BUILD_DIR="$build_dir" check-sanitized
```

The demo builds `send_smoke` against the system header and `-libverbs`, then
runs that same executable twice. For the native control, exit 77 means
enumeration succeeded without finding `softverbs0`. Its diagnostic includes
the number of native devices. Exit 78 means enumeration returned `ENOSYS`.
Use a host without a native device named `softverbs0` for this control.

With the library preloaded, exit 0 confirms that the program opened port 1
and used two local RC endpoints. It preposts receives, verifies that WRITE
copies bytes 3–7 to B's offsets 11–15 without consuming a receive, and checks
the SEND payloads, receive lengths, and sender and receiver completion IDs.
The demo target requires the expected exit codes and output. Loader
warnings, unexpected failures and timeouts fail the target.

To run the two invocations directly without rebuilding:

```sh
timeout --kill-after=2s 10s env -u LD_PRELOAD "$build_dir/strict/send_smoke" --demo
timeout --kill-after=2s 10s env LD_PRELOAD="$build_dir/strict/libsoftverbs.so" \
  "$build_dir/strict/send_smoke" --demo
```

The preloaded invocation prints:

```text
softverbs0 port 1 active
WRITE verified bytes 3-7 at B offsets 11-15 (sender completion only)
SEND/RECV verified 6- and 5-byte messages and completion IDs
```

Both check targets also run native and preloaded discovery, followed by
the memory, queue setup, WRITE, and SEND regression suites. Each process
has a 10-second timeout and a two-second kill grace.

## Supported behavior

The supported x86-64 ABI uses `IBVERBS_1.1` for discovery, PD operations,
CQ and QP setup, `ibv_reg_mr` and `ibv_dereg_mr`, and `IBVERBS_1.8` for
`ibv_reg_mr_iova2`. The system port wrapper clears the modern output before
the legacy symbol fills its 48-byte prefix.

Register caller-owned host buffers up to 1 GiB with identity IOVA. Ordinary
local reads, local writes and remote-write permission are recognized. Remote
write requires local write. SoftVerbs accepts the relaxed-ordering hint and
retains ordered semantics. Invalid intervals and missing local-write
permission return `EINVAL`. Nonidentity IOVA and unsupported access flags,
including zero-based access, return `EOPNOTSUPP`.

The synthetic device has three PD slots and sixteen MR slots shared across
all its contexts. Allocation failure and quota or key exhaustion return
NULL with `errno = ENOMEM`.
Every successful registration gets fresh numeric keys within one resident
library instance, including after reopening a context. Deregistration removes the live registration and leaves
the buffer in caller ownership. Keep the host allocation live until
deregistration. SoftVerbs checks the interval arithmetically and relies on
the caller for mapped, valid host storage. Use live handles and synchronize
their destruction with uses of the same handles.

The device shares four CQ slots and two RC QP slots across contexts. Use CQ
vector 0, a NULL completion channel and a depth request from 1 to 128.
Depth 1 grants two entries. A poll with a positive count progresses both
QPs in the selected context before draining the selected CQ. An empty
result returns 0 and leaves the output untouched. A negative count or
missing output with a positive count returns `-EINVAL`. Zero-count and
invalid polls do not drive progress.

Create an RC QP with both CQs and its PD in the same context. Each direction
can request up to 64 WRs and grants one SGE per WR. Inline data and shared
receive queues are unsupported. Use the required RC masks to move RESET to
INIT to RTR to RTS. Configure synthetic port 1, P_Key index 0, a distinct
live peer QPN in the same context, and zero read/atomic depths. Invalid
transitions return `EINVAL` and preserve the existing configuration.

Destroy QPs before their CQs and PDs, and release MRs before their PDs.
Associated CQs and PDs return `EBUSY` on early destruction. Closing a
context with live PDs or CQs returns `-1` with `errno = EBUSY`.
Busy operations leave the resources usable.

Post plain WRITE or SEND in RTS with one nonempty SGE and flags 0 or
`IBV_SEND_SIGNALED`. Post receives with one nonempty SGE in INIT, RTR or
RTS. Posting copies descriptors, retains the admitted prefix on error, and
reports the first immediate rejection through `bad_wr` when supplied.
Keep payload buffers alive and registered through completion or cancellation.
At execution, operations require a reciprocal peer in RTR or RTS and valid
keys, permissions and ranges. WRITE uses remote-write permissions and
leaves posted receives queued.

SEND matches the oldest posted receive and requires a locally writable
receive buffer. Successful receives report the actual message length
even when the sender skips its success completion. A missing receive
fails on the first execution attempt that can publish the requester error.
An invalid or short matched receive fails both endpoints. Failed QPs
flush pending sends and receives in order within each queue. If any needed
CQ lacks space, the outcome waits for a later poll. When both completions
share one CQ, SoftVerbs publishes the sender first. Drain expected
completions before destroying a QP. Destruction releases unmatched receives.

On real RC hardware the device can progress work independently, receiver
not ready errors can follow a timed retry sequence, and CQ overflow can
put a CQ into error. SoftVerbs progresses on polls, fails a missing receive
without timed retries, and stalls work before a CQ would overflow.

Use the preload on the synthetic device with one process, one context
for the connected pair, one application thread and host buffers. Immediate
data, atomics, device memory, async events, and forwarding real devices are
outside the current subset.
