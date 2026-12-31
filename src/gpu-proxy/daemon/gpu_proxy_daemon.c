/*
 * DeCloud GPU Proxy Daemon
 *
 * Host-side service that proxies CUDA Runtime API calls from guest VMs
 * to the real GPU. Supports two transports:
 *   - virtio-vsock (bare metal, CID-authenticated)
 *   - TCP over virbr0 (WSL2 fallback, token-authenticated)
 *
 * Each VM connects with its unique CID (vsock) or auth token (TCP).
 * The daemon maintains per-connection state (loaded modules, registered
 * functions, streams, events) for isolation.
 *
 * Kernel launch uses the CUDA Driver API (cuModuleLoadData, cuModuleGetFunction,
 * cuLaunchKernel) because the Runtime API's cudaLaunchKernel requires the
 * actual host-side function pointer from the compiled fat binary, which we
 * don't have — the guest sends us raw PTX/cubin instead.
 *
 * Build: gcc -o gpu-proxy-daemon gpu_proxy_daemon.c -lcuda -lcudart -lpthread
 * Run:   gpu-proxy-daemon [-p port] [-T 192.168.122.1] [-v]
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <poll.h>
#include <pthread.h>
#include <errno.h>
#include <time.h>
#include <sys/socket.h>
#include <linux/vm_sockets.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <sys/wait.h>
#include <sys/mman.h>

#include <dlfcn.h>

/* SEC-1 worker exit codes */
#define GPU_EX_OK             0
#define GPU_EX_KERNEL_TIMEOUT 70   /* worker self-terminated on runaway kernel */
#define GPU_EX_CUINIT         71   /* child cuInit failed */

/* SEC-1 Phase 3: per-context VRAM overhead.
 * Each forked worker's CUDA primary context consumes driver state + reserved
 * heap (~200-400MB on consumer GPUs). Deducted from the tenant's enforced quota
 * so per-VM physical usage (context + tenant) stays within the node's reservation,
 * keeping FILTER 5 headroom honest. Conservative-high: under-estimating reopens
 * over-packing; over-estimating only mildly shrinks usable VRAM. Tune from
 * hardware measurements once available.
 * GPU_CONTEXT_MIN_USABLE floors the result so a tiny request isn't reduced to an
 * unusable quota — such connections are rejected at HELLO instead. */
#define GPU_CONTEXT_OVERHEAD_BYTES (400ULL * 1024 * 1024)   /* 400 MB */
#define GPU_CONTEXT_MIN_USABLE     (256ULL * 1024 * 1024)   /* 256 MB floor */

#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include "../proto/gpu_proxy_proto.h"

/* ================================================================
 * SEC-1: per-VM isolation mode
 * ================================================================ */
typedef enum {
    ISOLATION_AUTO = 0,   /* fork per connection when GPU present (default) */
    ISOLATION_THREADED,   /* legacy shared-context, NO isolation */
    ISOLATION_FORK        /* force fork */
} isolation_mode_t;

static isolation_mode_t g_isolation_mode = ISOLATION_AUTO;
static int g_in_forked_worker = 0;   /* set to 1 in the child after fork */
static int g_gpu_available    = 0;   /* device count (probe / cuInit) */
static int g_vsock_listen_fd  = -1;  /* hoisted so children can close it */
static int g_tcp_listen_fd    = -1;

/* ================================================================
 * Logging (defined early — used by token registry and all handlers)
 * ================================================================ */

#define LOG_INFO(fmt, ...) \
    fprintf(stdout, "[gpu-proxy] " fmt "\n", ##__VA_ARGS__)
#define LOG_ERR(fmt, ...) \
    fprintf(stderr, "[gpu-proxy] ERROR: " fmt "\n", ##__VA_ARGS__)
#define LOG_DBG(fmt, ...) \
    do { if (g_verbose) fprintf(stdout, "[gpu-proxy] DBG: " fmt "\n", ##__VA_ARGS__); } while(0)

/* ================================================================
 * Per-tenant VRAM quota ledger (shared across forked workers)
 *
 * Each connection owns one slot. handle_malloc enforces against the SUM of
 * live slots for the same vm_id, so a VM's TOTAL allocation across all its
 * connections is capped — not each connection independently.
 *
 * Created with MAP_SHARED|MAP_ANONYMOUS by the supervisor BEFORE it forks,
 * so every worker inherits the same physical pages. Self-healing: a slot
 * whose PID is no longer alive is skipped and cleared while summing, so a
 * SIGKILL'd worker (no cleanup) cannot leak budget. Fail-safe: a stale slot
 * over-counts (tenant gets less), never under-counts (never over-allocates).
 * ================================================================ */
#define MAX_QUOTA_SLOTS 1024   /* total concurrent connections across all VMs */

typedef struct {
    char     vm_id[64];
    pid_t    pid;             /* owning worker; 0 = free slot */
    uint64_t allocated;       /* bytes this connection currently holds */
} VmQuotaSlot;

static VmQuotaSlot *g_quota_slots = NULL;          /* mmap'd shared array */
static int          g_my_quota_slot = -1;          /* this worker's slot index */

/* Coarse spinlock in shared memory (one int, atomic CAS). Allocation is not a
 * hot path (model load, not per-token), so a simple spinlock is fine and avoids
 * the setup cost / signal-safety questions of a PROCESS_SHARED pthread mutex. */
static int *g_quota_lock = NULL;

static void quota_lock(void)   { while (__sync_lock_test_and_set(g_quota_lock, 1)) { /* spin */ } }
static void quota_unlock(void) { __sync_lock_release(g_quota_lock); }

/* Create the shared ledger. Called once by the supervisor before forking. */
static void quota_ledger_init(void)
{
    size_t sz = sizeof(int) + sizeof(VmQuotaSlot) * MAX_QUOTA_SLOTS;
    void *region = mmap(NULL, sz, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) {
        LOG_ERR("quota ledger mmap failed: %s — per-tenant quota DISABLED", strerror(errno));
        g_quota_slots = NULL;
        return;
    }
    g_quota_lock  = (int *)region;
    *g_quota_lock = 0;
    g_quota_slots = (VmQuotaSlot *)((char *)region + sizeof(int));
    memset(g_quota_slots, 0, sizeof(VmQuotaSlot) * MAX_QUOTA_SLOTS);
    LOG_INFO("Per-tenant VRAM quota ledger ready (%d slots, shared)", MAX_QUOTA_SLOTS);
}

/* Claim a free slot for this worker's connection. Called once per worker after
 * HELLO succeeds (vm_id known). Returns slot index or -1 if full/disabled. */
static int quota_slot_claim(const char *vm_id)
{
    if (!g_quota_slots) return -1;
    quota_lock();
    int idx = -1;
    for (int i = 0; i < MAX_QUOTA_SLOTS; i++) {
        if (g_quota_slots[i].pid == 0) {
            g_quota_slots[i].pid = getpid();
            g_quota_slots[i].allocated = 0;
            strncpy(g_quota_slots[i].vm_id, vm_id, sizeof(g_quota_slots[i].vm_id) - 1);
            g_quota_slots[i].vm_id[sizeof(g_quota_slots[i].vm_id) - 1] = '\0';
            idx = i;
            break;
        }
    }
    quota_unlock();
    if (idx < 0) LOG_ERR("quota ledger full (%d slots) — VM %s unaccounted", MAX_QUOTA_SLOTS, vm_id);
    return idx;
}

/* Release this worker's slot (normal disconnect). Hard-kill is handled by the
 * PID-liveness sweep in quota_vm_total(). */
static void quota_slot_release(void)
{
    if (!g_quota_slots || g_my_quota_slot < 0) return;
    quota_lock();
    memset(&g_quota_slots[g_my_quota_slot], 0, sizeof(VmQuotaSlot));
    quota_unlock();
    g_my_quota_slot = -1;
}

/* Sum live allocations for a vm_id. Self-healing: clears slots whose owning
 * PID is dead (kill(pid,0) == ESRCH). Caller must hold the lock. */
static uint64_t quota_vm_total_locked(const char *vm_id)
{
    uint64_t total = 0;
    for (int i = 0; i < MAX_QUOTA_SLOTS; i++) {
        if (g_quota_slots[i].pid == 0) continue;
        /* Reap dead owners: a SIGKILL'd worker left its slot behind. */
        if (kill(g_quota_slots[i].pid, 0) != 0 && errno == ESRCH) {
            memset(&g_quota_slots[i], 0, sizeof(VmQuotaSlot));
            continue;
        }
        if (strncmp(g_quota_slots[i].vm_id, vm_id, sizeof(g_quota_slots[i].vm_id)) == 0)
            total += g_quota_slots[i].allocated;
    }
    return total;
}

static uint64_t quota_vm_total(const char *vm_id)
{
    if (!g_quota_slots) return 0;
    quota_lock();
    uint64_t total = quota_vm_total_locked(vm_id);
    quota_unlock();
    return total;
}

/* Count size bytes for this connection, if the VM's total stays within limit
 * (0 = unlimited). Checking and counting happen under one lock, so requests made
 * at the same moment can't all see the same free room. Returns 1 if counted.
 * Without a ledger slot a limit can't be enforced, so the answer is then no. */
static int quota_reserve(const char *vm_id, uint64_t limit, uint64_t size, uint64_t *used)
{
    *used = 0;
    if (!g_quota_slots || g_my_quota_slot < 0) return limit == 0;
    quota_lock();
    *used = quota_vm_total_locked(vm_id);
    int ok = limit == 0 || (*used <= limit && size <= limit - *used);
    if (ok) g_quota_slots[g_my_quota_slot].allocated += size;
    quota_unlock();
    return ok;
}

static void quota_give_back(uint64_t size)
{
    if (!g_quota_slots || g_my_quota_slot < 0) return;
    quota_lock();
    uint64_t *held = &g_quota_slots[g_my_quota_slot].allocated;
    *held = *held >= size ? *held - size : 0;
    quota_unlock();
}

static void *connection_handler(void *arg);  /* defined later in file */

/*
 * cuFuncGetParamInfo (CUDA 12.0+ Driver API) may be missing from
 * the linked libcuda.so (e.g. WSL2 stubs). We look it up via dlsym
 * at runtime so the daemon still compiles/links everywhere, and
 * falls back to "sizes unknown" when the symbol isn't available.
 */
typedef CUresult (*pfn_cuFuncGetParamInfo)(CUfunction, size_t, size_t *, size_t *);
static pfn_cuFuncGetParamInfo g_cuFuncGetParamInfo = NULL;
static int g_cuFuncGetParamInfo_resolved = 0;

static pfn_cuFuncGetParamInfo resolve_cuFuncGetParamInfo(void)
{
    if (!g_cuFuncGetParamInfo_resolved) {
        g_cuFuncGetParamInfo = (pfn_cuFuncGetParamInfo)dlsym(RTLD_DEFAULT, "cuFuncGetParamInfo");
        g_cuFuncGetParamInfo_resolved = 1;
    }
    return g_cuFuncGetParamInfo;
}

/* ================================================================
 * Globals
 * ================================================================ */

static int g_verbose = 0;
static volatile sig_atomic_t g_running = 1;
static volatile sig_atomic_t g_reload_tokens = 0;
static uint64_t g_kernel_timeout_us = GPU_DEFAULT_KERNEL_TIMEOUT_US;

/* TCP fallback transport */
static int g_tcp_enabled = 0;
static const char *g_tcp_bind = GPU_PROXY_TCP_BIND;

/* Monotonic clock helper — returns microseconds since an arbitrary epoch */
static uint64_t now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}


/* ================================================================
 * Auth token registry — maps tokens to VM identifiers.
 * Tokens are loaded from a file written by NodeAgent.
 * File format: one line per VM: <hex_token> <vm_id>
 * ================================================================ */
#define MAX_TOKENS 256

typedef struct {
    char     token[GPU_PROXY_TOKEN_LEN + 1];
    char     vm_id[64];
    uint64_t quota_bytes;   /* VRAM quota, 0 = unlimited */
    unsigned int cid;       /* vsock guest CID, 0 = none (TCP-only/WSL2) */
    int      active;
} TokenEntry;

static TokenEntry g_tokens[MAX_TOKENS];
static pthread_mutex_t g_token_lock = PTHREAD_MUTEX_INITIALIZER;

/* Path to the token registry file managed by NodeAgent */
static const char *g_token_file = "/var/lib/decloud/gpu-proxy-tokens";

static void load_tokens(void)
{
    pthread_mutex_lock(&g_token_lock);
    g_reload_tokens = 0;   /* under the lock: whoever sees 0 here then waits for the new list */
    memset(g_tokens, 0, sizeof(g_tokens));

    FILE *f = fopen(g_token_file, "r");
    if (!f) {
        LOG_DBG("No token file at %s (vsock-only mode)", g_token_file);
        pthread_mutex_unlock(&g_token_lock);
        return;
    }

    /* Our own buffer, so that no copy of the keys stays behind in freed memory */
    static char file_buf[4096];
    setvbuf(f, file_buf, _IOFBF, sizeof(file_buf));

    char line[256], hex_token[65];
    int count = 0;
    while (fgets(line, sizeof(line), f) && count < MAX_TOKENS) {
        char vm_id[64];
        unsigned long long quota = 0; /* optional 3rd field, 0 = unlimited */
        unsigned int cid = 0;         /* optional 4th field, 0 = none (TCP) */

        /* Format: <hex_token> <vm_id> [<quota_bytes>] [<cid>]
         * 3rd/4th fields optional — legacy 2-/3-field lines still valid. */
        int parsed = sscanf(line, "%64s %63s %llu %u", hex_token, vm_id, &quota, &cid);
        if (parsed < 2) continue;

        /* Parse hex string → bytes */
        size_t tlen = strlen(hex_token);
        if (tlen != GPU_PROXY_TOKEN_LEN * 2) continue;

        TokenEntry *e = &g_tokens[count];
        for (int i = 0; i < GPU_PROXY_TOKEN_LEN; i++) {
            unsigned int byte;
            sscanf(&hex_token[i * 2], "%02x", &byte);
            e->token[i] = (uint8_t)byte;
        }
        strncpy(e->vm_id, vm_id, sizeof(e->vm_id) - 1);
        e->quota_bytes = (uint64_t)quota;
        e->cid = cid;
        e->active = 1;
        count++;
    }

    fclose(f);
    explicit_bzero(file_buf, sizeof(file_buf));
    explicit_bzero(line, sizeof(line));
    explicit_bzero(hex_token, sizeof(hex_token));
    LOG_INFO("Loaded %d auth token(s) from %s", count, g_token_file);
    pthread_mutex_unlock(&g_token_lock);
}

static int validate_token(const uint8_t *token, char *vm_id_out, size_t vm_id_size,
                          uint64_t *quota_out)
{
    /* All-zero token = vsock (no auth needed, CID is authoritative) */
    int all_zero = 1;
    for (int i = 0; i < GPU_PROXY_TOKEN_LEN; i++) {
        if (token[i] != 0) { all_zero = 0; break; }
    }
    if (all_zero) return 0; /* Not a TCP auth attempt */

    pthread_mutex_lock(&g_token_lock);
    for (int i = 0; i < MAX_TOKENS; i++) {
        if (!g_tokens[i].active) continue;
        if (memcmp(g_tokens[i].token, token, GPU_PROXY_TOKEN_LEN) == 0) {
            if (vm_id_out) strncpy(vm_id_out, g_tokens[i].vm_id, vm_id_size - 1);
            if (quota_out) *quota_out = g_tokens[i].quota_bytes;
            pthread_mutex_unlock(&g_token_lock);
            return 1; /* Valid */
        }
    }
    pthread_mutex_unlock(&g_token_lock);
    return -1; /* Invalid token */
}

/* Resolve a vsock guest CID → vm_id + quota from the registry.
 * vsock connections carry no token; the guest's source CID (peer.svm_cid,
 * captured at accept) is authoritative. Returns 1 and fills outputs on match,
 * 0 if the CID isn't registered (the connection is then refused). */
static int resolve_cid(unsigned int cid, char *vm_id_out, size_t vm_id_size,
                       uint64_t *quota_out)
{
    if (cid == 0) return 0;   /* 0 = no vsock mapping */
    pthread_mutex_lock(&g_token_lock);
    for (int i = 0; i < MAX_TOKENS; i++) {
        if (!g_tokens[i].active) continue;
        if (g_tokens[i].cid == cid) {
            if (vm_id_out) {
                strncpy(vm_id_out, g_tokens[i].vm_id, vm_id_size - 1);
                vm_id_out[vm_id_size - 1] = '\0';
            }
            if (quota_out) *quota_out = g_tokens[i].quota_bytes;
            pthread_mutex_unlock(&g_token_lock);
            return 1;
        }
    }
    pthread_mutex_unlock(&g_token_lock);
    return 0; /* CID not registered */
}

/* ================================================================
 * I/O helpers — read/write exactly N bytes
 * ================================================================ */

static int read_exact(int fd, void *buf, size_t len)
{
    size_t done = 0;
    while (done < len) {
        ssize_t n = read(fd, (char *)buf + done, len - done);
        if (n <= 0) {
            if (n == 0) return -1;   /* EOF */
            if (errno == EINTR) continue;
            return -1;
        }
        done += n;
    }
    return 0;
}

static int write_exact(int fd, const void *buf, size_t len)
{
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, (const char *)buf + done, len - done);
        if (n <= 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        done += n;
    }
    return 0;
}

/* ================================================================
 * Send a response header (optionally followed by payload)
 * ================================================================ */

static int send_response(int fd, uint8_t cmd, int32_t status,
                         const void *payload, uint32_t payload_len)
{
    GpuProxyHeader hdr = {
        .magic       = GPU_PROXY_MAGIC,
        .version     = GPU_PROXY_VERSION,
        .cmd         = cmd,
        .flags       = 0,
        .payload_len = payload_len,
        .status      = status,
    };
    if (write_exact(fd, &hdr, sizeof(hdr)) < 0) return -1;
    if (payload_len > 0 && payload) {
        if (write_exact(fd, payload, payload_len) < 0) return -1;
    }
    return 0;
}

/* ================================================================
 * Per-connection state: modules, functions, streams, events
 *
 * Each VM connection gets its own set of loaded CUDA modules and
 * registered functions. This provides isolation between VMs and
 * ensures cleanup when a VM disconnects.
 * ================================================================ */

#define MAX_MODULES   512
#define MAX_FUNCTIONS 65536
#define MAX_STREAMS   64
#define MAX_EVENTS    128

typedef struct {
    CUmodule  module;
    int       in_use;
} ModuleSlot;

typedef struct {
    uint64_t   host_func_ptr;   /* Shim-side key */
    CUfunction cu_func;         /* Driver API function handle */
    uint32_t   num_params;
    uint32_t   param_sizes[GPU_MAX_KERNEL_PARAMS];
    uint32_t   param_offsets[GPU_MAX_KERNEL_PARAMS]; /* Byte offset for serialized args */
    int        in_use;
} FunctionSlot;

typedef struct {
    cudaStream_t stream;
    int          in_use;
} StreamSlot;

typedef struct {
    cudaEvent_t event;
    int         in_use;
} EventSlot;

/* Per-allocation tracking for memory quota enforcement */
#define MAX_ALLOCS 4096

/* Steps handed to the card that may not be finished yet */
#define MAX_QUEUED 64

typedef struct {
    uint64_t device_ptr;
    uint64_t size;
    int      in_use;
} AllocSlot;

typedef struct {
    int          is_tcp;
    int          no_answer;      /* the command being handled wants no answer */
    int32_t      late_error;     /* error of such a command, not reported yet */
    int          logged_in;      /* HELLO accepted; nothing else is served before */
    char         vm_id[64];
    int          fd;
    unsigned int peer_cid;

    /* Per-connection CUDA Driver API context */
    CUcontext    cu_ctx;
    cublasHandle_t cublas_handle;   /* Lazy-init on first GEMM RPC */
    cublasLtHandle_t cublaslt_handle;

    ModuleSlot   modules[MAX_MODULES];
    FunctionSlot functions[MAX_FUNCTIONS];
    StreamSlot   streams[MAX_STREAMS];
    EventSlot    events[MAX_EVENTS];

    /* Memory quota enforcement */
    uint64_t  memory_quota;       /* 0 = unlimited */
    uint64_t  memory_allocated;   /* Current total allocated bytes */
    uint64_t  peak_memory;        /* High-water mark */
    uint64_t  total_alloc_bytes;  /* Cumulative allocation total */
    AllocSlot allocs[MAX_ALLOCS]; /* Track individual allocations */

    /* Steps on their way, all on one stream; each has an event that marks its end.
     * See "steps on their way" below. */
    CUevent   step_end[MAX_QUEUED];
    int       step_events;        /* the events exist */
    uint32_t  steps_first;        /* index of the oldest */
    uint32_t  steps_queued;
    CUstream  steps_stream;
    uint64_t  steps_turn_us;      /* when the oldest was first seen to be the next to finish */
    uint64_t  steps_looked_us;    /* last look at them */
    uint64_t  steps_busy_us;      /* when the card began this row of steps */

    /* Metering / billing */
    uint64_t  connect_time_us;    /* Timestamp of connection start */
    uint32_t  kernel_launches;    /* Total kernel launches */
    uint32_t  answers;            /* Commands the guest had to wait for */
    uint32_t  kernel_timeouts;    /* Kernels killed by timeout */
    uint64_t  kernel_time_us;     /* Cumulative kernel execution time */
} ConnectionCtx;

/* ================================================================
 * Module / function lookup helpers
 * ================================================================ */

static int alloc_module_slot(ConnectionCtx *ctx)
{
    for (int i = 0; i < MAX_MODULES; i++) {
        if (!ctx->modules[i].in_use) return i;
    }
    return -1;
}

static int alloc_function_slot(ConnectionCtx *ctx)
{
    for (int i = 0; i < MAX_FUNCTIONS; i++) {
        if (!ctx->functions[i].in_use) return i;
    }
    return -1;
}

static FunctionSlot *find_function(ConnectionCtx *ctx, uint64_t host_func_ptr)
{
    for (int i = 0; i < MAX_FUNCTIONS; i++) {
        if (ctx->functions[i].in_use &&
            ctx->functions[i].host_func_ptr == host_func_ptr)
            return &ctx->functions[i];
    }
    return NULL;
}

static int alloc_stream_slot(ConnectionCtx *ctx)
{
    for (int i = 0; i < MAX_STREAMS; i++) {
        if (!ctx->streams[i].in_use) return i;
    }
    return -1;
}

static StreamSlot *find_stream(ConnectionCtx *ctx, uint64_t handle)
{
    if (handle == 0) return NULL; /* default stream */
    for (int i = 0; i < MAX_STREAMS; i++) {
        if (ctx->streams[i].in_use &&
            (uint64_t)(uintptr_t)ctx->streams[i].stream == handle)
            return &ctx->streams[i];
    }
    return NULL;
}

static int alloc_event_slot(ConnectionCtx *ctx)
{
    for (int i = 0; i < MAX_EVENTS; i++) {
        if (!ctx->events[i].in_use) return i;
    }
    return -1;
}

static EventSlot *find_event(ConnectionCtx *ctx, uint64_t handle)
{
    for (int i = 0; i < MAX_EVENTS; i++) {
        if (ctx->events[i].in_use &&
            (uint64_t)(uintptr_t)ctx->events[i].event == handle)
            return &ctx->events[i];
    }
    return NULL;
}

/* Resolve a stream handle from the wire to a cudaStream_t.
 * 0 means the default stream (NULL). */
static cudaStream_t resolve_stream(ConnectionCtx *ctx, uint64_t handle)
{
    if (handle == 0) return NULL;
    StreamSlot *s = find_stream(ctx, handle);
    return s ? s->stream : NULL;
}

/* Resolve an event handle from the wire to a cudaEvent_t. */
static cudaEvent_t resolve_event(ConnectionCtx *ctx, uint64_t handle)
{
    EventSlot *e = find_event(ctx, handle);
    return e ? e->event : NULL;
}

/* Free all per-connection CUDA resources */
static void cleanup_connection(ConnectionCtx *ctx)
{
    /* Log final usage stats for billing */
    if (ctx->connect_time_us > 0) {
        uint64_t uptime = now_us() - ctx->connect_time_us;
        LOG_INFO("%s %s final stats: mem_peak=%lu alloc_total=%lu "
                 "kernels=%u answers=%u timeouts=%u ktime=%lu µs uptime=%lu µs",
                 ctx->is_tcp ? "VM" : "CID",
                 ctx->is_tcp ? ctx->vm_id : "vsock",
                 (unsigned long)ctx->peak_memory,
                 (unsigned long)ctx->total_alloc_bytes,
                 ctx->kernel_launches,
                 ctx->answers,
                 ctx->kernel_timeouts,
                 (unsigned long)ctx->kernel_time_us,
                 (unsigned long)uptime);
    }

    /* Free tracked device allocations (SEC-1: scrub before free) */
    for (int i = 0; i < MAX_ALLOCS; i++) {
        if (ctx->allocs[i].in_use) {
            if (ctx->allocs[i].size > 0)
                cudaMemset((void *)(uintptr_t)ctx->allocs[i].device_ptr,
                           0, (size_t)ctx->allocs[i].size);
            cudaFree((void *)(uintptr_t)ctx->allocs[i].device_ptr);
            ctx->allocs[i].in_use = 0;
        }
    }

    for (int i = 0; i < MAX_EVENTS; i++) {
        if (ctx->events[i].in_use) {
            cudaEventDestroy(ctx->events[i].event);
            ctx->events[i].in_use = 0;
        }
    }
    for (int i = 0; i < MAX_STREAMS; i++) {
        if (ctx->streams[i].in_use) {
            cudaStreamDestroy(ctx->streams[i].stream);
            ctx->streams[i].in_use = 0;
        }
    }
    for (int i = 0; i < MAX_FUNCTIONS; i++) {
        ctx->functions[i].in_use = 0;
    }
    for (int i = 0; i < MAX_MODULES; i++) {
        if (ctx->modules[i].in_use) {
            cuModuleUnload(ctx->modules[i].module);
            ctx->modules[i].in_use = 0;
        }
    }
    if (ctx->step_events) {
        for (int i = 0; i < MAX_QUEUED; i++) cuEventDestroy(ctx->step_end[i]);
        ctx->step_events = 0;
    }
    /* Destroy cuBLAS handle before CUDA context */
    if (ctx->cublas_handle) {
        cublasDestroy_v2(ctx->cublas_handle);
        ctx->cublas_handle = NULL;
    }

    if (ctx->cublaslt_handle) {
        cublasLtDestroy(ctx->cublaslt_handle);
        ctx->cublaslt_handle = NULL;
    }

    if (ctx->cu_ctx) {
        cuCtxDestroy(ctx->cu_ctx);
        ctx->cu_ctx = NULL;
    }
}

/* ================================================================
 * Command handlers — HELLO (with TCP auth validation)
 * ================================================================ */

/* On some Linux machines the card can use any memory of the program that drives it
 * (Heterogeneous Memory Management). A customer's step could then reach this program's
 * own memory. Refuse to share such a card. */
static int card_stays_out_of_our_memory(void)
{
    int reaches = 1;
    cudaError_t err = cudaDeviceGetAttribute(&reaches, cudaDevAttrPageableMemoryAccess, 0);
    if (err == cudaSuccess && !reaches) return 1;
    LOG_ERR("This card can't be shared: it can use this program's own memory (err=%d). "
            "Load the nvidia-uvm module with uvm_disable_hmm=1 to change that.", err);
    return 0;
}

static int handle_hello(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    GpuHelloRequest req;
    if (len < sizeof(req)) {
        return send_response(ctx->fd, GPU_CMD_HELLO, -1, NULL, 0);
    }
    memcpy(&req, payload, sizeof(req));

    /* Validate auth token for TCP connections BEFORE sending success */
    if (ctx->is_tcp) {
        char vm_id[64] = {0};
        uint64_t vm_quota = 0;
        int tok_result = validate_token(req.auth_token, vm_id, sizeof(vm_id), &vm_quota);
        if (tok_result != 1) {   /* no token (0) is no more welcome than a wrong one (-1) */
            LOG_ERR("TCP connection rejected: missing or invalid auth token (PID %u)", req.pid);
            send_response(ctx->fd, GPU_CMD_HELLO, -1, NULL, 0);
            return -1; /* Triggers disconnect */
        }
        strncpy(ctx->vm_id, vm_id, sizeof(ctx->vm_id) - 1);
        LOG_INFO("TCP auth OK: VM %s (PID %u, shim v%u)",
                 vm_id, req.pid, req.shim_version);
        /* Set by the host before VM boot via the token registry; the tenant
         * cannot modify it from inside the VM. */
        ctx->memory_quota = vm_quota;

        /* SEC-1 Phase 3: in a forked worker (own CUDA context), reserve the
         * context's overhead out of the tenant's quota so context + tenant
         * stays within the node's reservation. Threaded mode shares one context
         * (no per-VM overhead) and is left unchanged. Unlimited (0) untouched. */
        if (g_in_forked_worker && ctx->memory_quota > 0) {
            if (ctx->memory_quota <= GPU_CONTEXT_OVERHEAD_BYTES + GPU_CONTEXT_MIN_USABLE) {
                LOG_ERR("VM %s: VRAM quota %llu MB too small for isolated worker "
                        "(needs > %llu MB context overhead + %llu MB minimum) — rejecting",
                        ctx->vm_id,
                        (unsigned long long)(ctx->memory_quota / (1024 * 1024)),
                        (unsigned long long)(GPU_CONTEXT_OVERHEAD_BYTES / (1024 * 1024)),
                        (unsigned long long)(GPU_CONTEXT_MIN_USABLE / (1024 * 1024)));
                send_response(ctx->fd, GPU_CMD_HELLO, -1, NULL, 0);
                return -1; /* Triggers disconnect */
            }
            uint64_t requested = ctx->memory_quota;
            ctx->memory_quota = requested - GPU_CONTEXT_OVERHEAD_BYTES;
            LOG_INFO("VM %s: VRAM quota %llu MB requested, %llu MB usable "
                     "(%llu MB reserved for isolated CUDA context)",
                     ctx->vm_id,
                     (unsigned long long)(requested / (1024 * 1024)),
                     (unsigned long long)(ctx->memory_quota / (1024 * 1024)),
                     (unsigned long long)(GPU_CONTEXT_OVERHEAD_BYTES / (1024 * 1024)));
        } else if (ctx->memory_quota > 0) {
            LOG_INFO("VM %s: VRAM quota applied at connect: %llu bytes (%llu MB)",
                     ctx->vm_id,
                     (unsigned long long)ctx->memory_quota,
                     (unsigned long long)(ctx->memory_quota / (1024 * 1024)));
        } else {
            LOG_INFO("VM %s: no VRAM quota (unlimited)", ctx->vm_id);
        }

        /* Claim this connection's slot in the shared per-tenant ledger so its
         * allocations count toward the VM total across all its connections. */
        g_my_quota_slot = quota_slot_claim(ctx->vm_id);
    } else {
        /* vsock path: no token, but the guest's source CID (ctx->peer_cid,
         * set at accept from peer.svm_cid) identifies the VM. Resolve vm_id +
         * quota from the CID registry so quota is enforced on bare metal too. */
        char vm_id[64] = {0};
        uint64_t vm_quota = 0;
        if (resolve_cid(ctx->peer_cid, vm_id, sizeof(vm_id), &vm_quota)) {
            strncpy(ctx->vm_id, vm_id, sizeof(ctx->vm_id) - 1);
            ctx->memory_quota = vm_quota;
            LOG_INFO("vsock CID %u → VM %s", ctx->peer_cid, vm_id);

            /* Same Phase-3 per-context overhead reservation as the TCP path. */
            if (g_in_forked_worker && ctx->memory_quota > 0) {
                if (ctx->memory_quota <= GPU_CONTEXT_OVERHEAD_BYTES + GPU_CONTEXT_MIN_USABLE) {
                    LOG_ERR("VM %s: VRAM quota %llu MB too small for isolated worker "
                            "(needs > %llu MB overhead + %llu MB min) — rejecting",
                            ctx->vm_id,
                            (unsigned long long)(ctx->memory_quota / (1024 * 1024)),
                            (unsigned long long)(GPU_CONTEXT_OVERHEAD_BYTES / (1024 * 1024)),
                            (unsigned long long)(GPU_CONTEXT_MIN_USABLE / (1024 * 1024)));
                    send_response(ctx->fd, GPU_CMD_HELLO, -1, NULL, 0);
                    return -1;
                }
                uint64_t requested = ctx->memory_quota;
                ctx->memory_quota = requested - GPU_CONTEXT_OVERHEAD_BYTES;
                LOG_INFO("VM %s: VRAM quota %llu MB requested, %llu MB usable "
                         "(%llu MB reserved for isolated CUDA context)",
                         ctx->vm_id,
                         (unsigned long long)(requested / (1024 * 1024)),
                         (unsigned long long)(ctx->memory_quota / (1024 * 1024)),
                         (unsigned long long)(GPU_CONTEXT_OVERHEAD_BYTES / (1024 * 1024)));
            } else if (ctx->memory_quota > 0) {
                LOG_INFO("VM %s: VRAM quota applied at connect: %llu bytes (%llu MB)",
                         ctx->vm_id,
                         (unsigned long long)ctx->memory_quota,
                         (unsigned long long)(ctx->memory_quota / (1024 * 1024)));
            }
            g_my_quota_slot = quota_slot_claim(ctx->vm_id);
        } else {
            LOG_ERR("vsock CID %u: not a VM with a GPU on this node — rejecting",
                    ctx->peer_cid);
            send_response(ctx->fd, GPU_CMD_HELLO, -1, NULL, 0);
            return -1;
        }
    }

    if (!card_stays_out_of_our_memory()) {
        send_response(ctx->fd, GPU_CMD_HELLO, cudaErrorNotSupported, NULL, 0);
        return -1;
    }

    ctx->logged_in = 1;
    /* This process now works for one customer only: keep no other customer's key in it. */
    if (g_in_forked_worker) explicit_bzero(g_tokens, sizeof(g_tokens));

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);

    LOG_INFO("HELLO from %s PID %u (shim v%u), %d GPU(s) available",
             ctx->is_tcp ? ctx->vm_id : "vsock CID",
             req.pid, req.shim_version, count);

    GpuHelloResponse resp = {
        .daemon_version = GPU_PROXY_VERSION,
        .device_count   = (uint32_t)count,
    };

    return send_response(ctx->fd, GPU_CMD_HELLO, (int32_t)err,
                         &resp, sizeof(resp));
}

/* ================================================================
 * Command handlers — device management, memory, sync
 * ================================================================ */

static int handle_get_device_count(int fd)
{
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);

    GpuGetDeviceCountResponse resp = { .count = count };
    return send_response(fd, GPU_CMD_GET_DEVICE_COUNT, (int32_t)err,
                         &resp, sizeof(resp));
}

static int handle_get_device_properties(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    int fd = ctx->fd;
    GpuGetDevicePropertiesRequest req;
    if (len < sizeof(req)) {
        return send_response(fd, GPU_CMD_GET_DEVICE_PROPERTIES, -1, NULL, 0);
    }
    memcpy(&req, payload, sizeof(req));

    struct cudaDeviceProp props;
    cudaError_t err = cudaGetDeviceProperties(&props, req.device);

    GpuDeviceProperties resp;
    memset(&resp, 0, sizeof(resp));

    if (err == cudaSuccess) {
        strncpy(resp.name, props.name, sizeof(resp.name) - 1);
        resp.total_global_mem                = props.totalGlobalMem;
        /* The VM's share is its card, as in handle_mem_get_info. */
        if (ctx->memory_quota > 0 && resp.total_global_mem > ctx->memory_quota)
            resp.total_global_mem            = ctx->memory_quota;
        resp.shared_mem_per_block            = props.sharedMemPerBlock;
        resp.regs_per_block                  = props.regsPerBlock;
        resp.warp_size                       = props.warpSize;
        resp.max_threads_per_block           = props.maxThreadsPerBlock;
        resp.max_threads_dim[0]              = props.maxThreadsDim[0];
        resp.max_threads_dim[1]              = props.maxThreadsDim[1];
        resp.max_threads_dim[2]              = props.maxThreadsDim[2];
        resp.max_grid_size[0]                = props.maxGridSize[0];
        resp.max_grid_size[1]                = props.maxGridSize[1];
        resp.max_grid_size[2]                = props.maxGridSize[2];
        resp.clock_rate                      = props.clockRate;
        resp.multi_processor_count           = props.multiProcessorCount;
        resp.major                           = props.major;
        resp.minor                           = props.minor;
        resp.max_threads_per_multiprocessor  = props.maxThreadsPerMultiProcessor;
        resp.memory_clock_rate               = props.memoryClockRate;
        resp.memory_bus_width                = props.memoryBusWidth;
        resp.l2_cache_size                   = props.l2CacheSize;
    }

    return send_response(fd, GPU_CMD_GET_DEVICE_PROPERTIES, (int32_t)err,
                         &resp, sizeof(resp));
}

static int handle_set_device(int fd, const void *payload, uint32_t len)
{
    GpuSetDeviceRequest req;
    if (len < sizeof(req)) {
        return send_response(fd, GPU_CMD_SET_DEVICE, -1, NULL, 0);
    }
    memcpy(&req, payload, sizeof(req));

    cudaError_t err = cudaSetDevice(req.device);
    return send_response(fd, GPU_CMD_SET_DEVICE, (int32_t)err, NULL, 0);
}

static int handle_malloc(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    GpuMallocRequest req;
    if (len < sizeof(req)) {
        return send_response(ctx->fd, GPU_CMD_MALLOC, -1, NULL, 0);
    }
    memcpy(&req, payload, sizeof(req));

    /* Enforce memory quota — across ALL of this VM's connections, not just
     * this one. ctx->memory_quota is the per-connection post-overhead usable
     * ceiling; using it as the VM ceiling is conservative. */
    uint64_t vm_used;
    if (!quota_reserve(ctx->vm_id, ctx->memory_quota, req.size, &vm_used)) {
        LOG_ERR("CID %u VM %s: cudaMalloc(%lu) DENIED — would exceed VM quota "
                "(vm_used %lu + %lu > %lu)",
                ctx->peer_cid, ctx->vm_id, (unsigned long)req.size,
                (unsigned long)vm_used,
                (unsigned long)req.size,
                (unsigned long)ctx->memory_quota);
        return send_response(ctx->fd, GPU_CMD_MALLOC, cudaErrorMemoryAllocation, NULL, 0);
    }

    void *devptr = NULL;
    cudaError_t err = cudaMalloc(&devptr, (size_t)req.size);

    LOG_DBG("cudaMalloc(%lu) -> %p (err=%d)", (unsigned long)req.size, devptr, err);

    if (err != cudaSuccess) {
        quota_give_back(req.size);
    } else {
        /* Track allocation (per-connection, for stats) */
        ctx->memory_allocated += req.size;
        ctx->total_alloc_bytes += req.size;
        if (ctx->memory_allocated > ctx->peak_memory)
            ctx->peak_memory = ctx->memory_allocated;

        /* Record in alloc table for cleanup */
        for (int i = 0; i < MAX_ALLOCS; i++) {
            if (!ctx->allocs[i].in_use) {
                ctx->allocs[i].device_ptr = (uint64_t)(uintptr_t)devptr;
                ctx->allocs[i].size = req.size;
                ctx->allocs[i].in_use = 1;
                break;
            }
        }
    }

    GpuMallocResponse resp = {
        .device_ptr = (uint64_t)(uintptr_t)devptr,
    };
    return send_response(ctx->fd, GPU_CMD_MALLOC, (int32_t)err,
                         &resp, sizeof(resp));
}

static int handle_free(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    GpuFreeRequest req;
    if (len < sizeof(req)) {
        return send_response(ctx->fd, GPU_CMD_FREE, -1, NULL, 0);
    }
    memcpy(&req, payload, sizeof(req));

    void *devptr = (void *)(uintptr_t)req.device_ptr;

    /* Locate the tracked allocation first so we know its size for the wipe. */
    int slot = -1;
    uint64_t sz = 0;
    for (int i = 0; i < MAX_ALLOCS; i++) {
        if (ctx->allocs[i].in_use &&
            ctx->allocs[i].device_ptr == req.device_ptr) {
            slot = i;
            sz = ctx->allocs[i].size;
            break;
        }
    }

    /* SEC-1: scrub before free. cudaMalloc does not zero, and the driver does
     * not guarantee recycled VRAM is cleared between allocations/tenants. */
    if (sz > 0) cudaMemset(devptr, 0, (size_t)sz);

    cudaError_t err = cudaFree(devptr);
    LOG_DBG("cudaFree(%p, %lu bytes, wiped) -> err=%d",
            devptr, (unsigned long)sz, err);

    if (err == cudaSuccess && slot >= 0) {
        if (ctx->memory_allocated >= sz) ctx->memory_allocated -= sz;
        else                              ctx->memory_allocated = 0;
        ctx->allocs[slot].in_use = 0;

        quota_give_back(sz);
    }

    return send_response(ctx->fd, GPU_CMD_FREE, (int32_t)err, NULL, 0);
}

static int handle_memcpy(ConnectionCtx *ctx, const void *payload, uint32_t payload_len)
{
    int fd = ctx->fd;

    if (payload_len < sizeof(GpuMemcpyRequest)) {
        return send_response(fd, GPU_CMD_MEMCPY, -1, NULL, 0);
    }

    GpuMemcpyRequest req;
    memcpy(&req, payload, sizeof(req));

    const uint8_t *extra_data = (const uint8_t *)payload + sizeof(req);
    uint32_t extra_len = payload_len - sizeof(req);

    /* Ensure CUDA context is set for this connection — critical when
     * kernels and memcpy arrive on the same connection but the context
     * was only set by handle_launch_kernel previously. */
    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);

    cudaError_t err;

    switch (req.kind) {
    case GPU_MEMCPY_HOST_TO_DEVICE: {
        if (extra_len < req.count) {
            return send_response(fd, GPU_CMD_MEMCPY, -1, NULL, 0);
        }
        void *dst = (void *)(uintptr_t)req.dst;
        err = cudaMemcpy(dst, extra_data, (size_t)req.count,
                         cudaMemcpyHostToDevice);
        LOG_DBG("cudaMemcpy H2D %lu bytes -> %p (err=%d)",
                (unsigned long)req.count, dst, err);
        return send_response(fd, GPU_CMD_MEMCPY, (int32_t)err, NULL, 0);
    }

    case GPU_MEMCPY_DEVICE_TO_HOST: {
        void *src = (void *)(uintptr_t)req.src;
        void *buf = malloc((size_t)req.count);
        if (!buf) {
            return send_response(fd, GPU_CMD_MEMCPY, -1, NULL, 0);
        }
        /* Sync to ensure all preceding async kernel launches have
         * completed before reading their output.  Without this,
         * kernels on non-blocking streams may still be running when
         * cudaMemcpy reads the output buffer → stale/partial data. */
        cudaDeviceSynchronize();
        err = cudaMemcpy(buf, src, (size_t)req.count,
                         cudaMemcpyDeviceToHost);
        LOG_DBG("cudaMemcpy D2H %lu bytes from %p (err=%d)",
                (unsigned long)req.count, src, err);

        int rc;
        if (err == cudaSuccess) {
            rc = send_response(fd, GPU_CMD_MEMCPY, 0,
                               buf, (uint32_t)req.count);
        } else {
            rc = send_response(fd, GPU_CMD_MEMCPY, (int32_t)err, NULL, 0);
        }
        free(buf);
        return rc;
    }

    case GPU_MEMCPY_DEVICE_TO_DEVICE: {
        void *dst = (void *)(uintptr_t)req.dst;
        void *src = (void *)(uintptr_t)req.src;
        err = cudaMemcpy(dst, src, (size_t)req.count,
                         cudaMemcpyDeviceToDevice);
        return send_response(fd, GPU_CMD_MEMCPY, (int32_t)err, NULL, 0);
    }

    default:
        return send_response(fd, GPU_CMD_MEMCPY, -1, NULL, 0);
    }
}

static int handle_memcpy_2d(ConnectionCtx *ctx, const void *payload, uint32_t payload_len)
{
    int fd = ctx->fd;
    GpuMemcpy2DRequest req;
    uint64_t bytes;

    if (payload_len < sizeof(req)) {
        return send_response(fd, GPU_CMD_MEMCPY_2D, cudaErrorInvalidValue, NULL, 0);
    }
    memcpy(&req, payload, sizeof(req));
    if (__builtin_mul_overflow(req.width, req.height, &bytes)) {
        return send_response(fd, GPU_CMD_MEMCPY_2D, cudaErrorInvalidValue, NULL, 0);
    }

    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);

    /* Steps asked for before this copy must be done first (see handle_memcpy). */
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        return send_response(fd, GPU_CMD_MEMCPY_2D, (int32_t)err, NULL, 0);
    }

    void *dst = (void *)(uintptr_t)req.dst;
    const void *src = (const void *)(uintptr_t)req.src;

    switch (req.kind) {
    case GPU_MEMCPY_HOST_TO_DEVICE:
        if (payload_len - sizeof(req) != bytes) {
            return send_response(fd, GPU_CMD_MEMCPY_2D, cudaErrorInvalidValue, NULL, 0);
        }
        err = cudaMemcpy2D(dst, (size_t)req.dst_pitch,
                           (const uint8_t *)payload + sizeof(req), (size_t)req.width,
                           (size_t)req.width, (size_t)req.height, cudaMemcpyHostToDevice);
        break;

    case GPU_MEMCPY_DEVICE_TO_HOST: {
        if (bytes == 0 || bytes > GPU_PROXY_CHUNK_SIZE) {
            return send_response(fd, GPU_CMD_MEMCPY_2D, cudaErrorInvalidValue, NULL, 0);
        }
        void *buf = malloc((size_t)bytes);
        if (!buf) {
            return send_response(fd, GPU_CMD_MEMCPY_2D, cudaErrorMemoryAllocation, NULL, 0);
        }
        err = cudaMemcpy2D(buf, (size_t)req.width, src, (size_t)req.src_pitch,
                           (size_t)req.width, (size_t)req.height, cudaMemcpyDeviceToHost);
        int rc = err == cudaSuccess
            ? send_response(fd, GPU_CMD_MEMCPY_2D, 0, buf, (uint32_t)bytes)
            : send_response(fd, GPU_CMD_MEMCPY_2D, (int32_t)err, NULL, 0);
        free(buf);
        return rc;
    }

    case GPU_MEMCPY_DEVICE_TO_DEVICE:
        err = cudaMemcpy2D(dst, (size_t)req.dst_pitch, src, (size_t)req.src_pitch,
                           (size_t)req.width, (size_t)req.height, cudaMemcpyDeviceToDevice);
        break;

    default:
        err = cudaErrorInvalidMemcpyDirection;
    }

    LOG_DBG("cudaMemcpy2D kind=%d %lux%lu (err=%d)", req.kind,
            (unsigned long)req.width, (unsigned long)req.height, err);
    return send_response(fd, GPU_CMD_MEMCPY_2D, (int32_t)err, NULL, 0);
}

static int handle_memset(int fd, const void *payload, uint32_t len)
{
    GpuMemsetRequest req;
    if (len < sizeof(req)) {
        return send_response(fd, GPU_CMD_MEMSET, -1, NULL, 0);
    }
    memcpy(&req, payload, sizeof(req));

    void *devptr = (void *)(uintptr_t)req.device_ptr;
    cudaError_t err = cudaMemset(devptr, req.value, (size_t)req.count);
    return send_response(fd, GPU_CMD_MEMSET, (int32_t)err, NULL, 0);
}

static int handle_device_synchronize(int fd)
{
    cudaError_t err = cudaDeviceSynchronize();
    return send_response(fd, GPU_CMD_DEVICE_SYNCHRONIZE, (int32_t)err, NULL, 0);
}

/* ================================================================
 * Command handlers — module / function registration
 * ================================================================ */

/* The driver trusts the sizes and addresses inside a module and gets no length from us.
 * Refuse one that says it is longer than what was sent, or that points elsewhere. */
static int module_fits(const uint8_t *data, uint64_t len)
{
    uint32_t magic;
    if (len < 16) return 0;
    memcpy(&magic, data, sizeof(magic));
    if (magic == 0xBA55ED50) {              /* fat binary: magic, version, header size, size */
        uint16_t header;
        uint64_t size;
        memcpy(&header, data + 6, sizeof(header));
        memcpy(&size, data + 8, sizeof(size));
        return header <= len && size <= len - header;
    }
    if (magic == 0x464C457F) return 1;      /* ELF */
    if (magic == 0x466243B1) return 0;      /* wrapper: only holds an address */
    return data[len - 1] == '\0';           /* PTX is text */
}

static int handle_register_module(ConnectionCtx *ctx, const void *payload, uint32_t payload_len)
{
    if (payload_len < sizeof(GpuRegisterModuleRequest)) {
        return send_response(ctx->fd, GPU_CMD_REGISTER_MODULE, -1, NULL, 0);
    }

    GpuRegisterModuleRequest req;
    memcpy(&req, payload, sizeof(req));

    const void *fatbin_data = (const uint8_t *)payload + sizeof(req);
    uint32_t fatbin_len = payload_len - sizeof(req);

    if (fatbin_len < req.fatbin_size) {
        LOG_ERR("CID %u: register_module: fatbin truncated (%u < %lu)",
                ctx->peer_cid, fatbin_len, (unsigned long)req.fatbin_size);
        return send_response(ctx->fd, GPU_CMD_REGISTER_MODULE, -1, NULL, 0);
    }

    if (!module_fits(fatbin_data, req.fatbin_size)) {
        LOG_ERR("CID %u: register_module: longer than what was sent", ctx->peer_cid);
        return send_response(ctx->fd, GPU_CMD_REGISTER_MODULE, -1, NULL, 0);
    }

    int slot = alloc_module_slot(ctx);
    if (slot < 0) {
        LOG_ERR("CID %u: register_module: no free module slots", ctx->peer_cid);
        return send_response(ctx->fd, GPU_CMD_REGISTER_MODULE, -1, NULL, 0);
    }

    /* Ensure driver API context is initialized for this connection */
    if (!ctx->cu_ctx) {
        CUdevice dev;
        CUresult cr = cuDeviceGet(&dev, 0);
        if (cr != CUDA_SUCCESS) {
            LOG_ERR("CID %u: cuDeviceGet failed (%d)", ctx->peer_cid, cr);
            return send_response(ctx->fd, GPU_CMD_REGISTER_MODULE, (int32_t)cr, NULL, 0);
        }
        /* Use the PRIMARY context (same one the runtime API uses for
         * cudaMalloc/cudaMemcpy). cuCtxCreate would make a separate
         * context, causing CUDA_ERROR_INVALID_HANDLE on launch. */
        cr = cuDevicePrimaryCtxRetain(&ctx->cu_ctx, dev);
        if (cr != CUDA_SUCCESS) {
            LOG_ERR("CID %u: cuDevicePrimaryCtxRetain failed (%d)", ctx->peer_cid, cr);
            return send_response(ctx->fd, GPU_CMD_REGISTER_MODULE, (int32_t)cr, NULL, 0);
        }
        cr = cuCtxSetCurrent(ctx->cu_ctx);
        if (cr != CUDA_SUCCESS) {
            LOG_ERR("CID %u: cuCtxSetCurrent failed (%d)", ctx->peer_cid, cr);
        }
    } else {
        cuCtxSetCurrent(ctx->cu_ctx);
    }

    CUmodule mod;
    CUresult cr = cuModuleLoadData(&mod, fatbin_data);
    if (cr != CUDA_SUCCESS) {
        LOG_ERR("CID %u: cuModuleLoadData failed (%d)", ctx->peer_cid, cr);
        return send_response(ctx->fd, GPU_CMD_REGISTER_MODULE, (int32_t)cr, NULL, 0);
    }

    ctx->modules[slot].module = mod;
    ctx->modules[slot].in_use = 1;

    LOG_INFO("CID %u: registered module in slot %d (%u bytes fatbin)",
             ctx->peer_cid, slot, (unsigned)req.fatbin_size);

    GpuRegisterModuleResponse resp = {
        .module_handle = (uint64_t)slot,
    };
    return send_response(ctx->fd, GPU_CMD_REGISTER_MODULE, 0,
                         &resp, sizeof(resp));
}

static int handle_unregister_module(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    if (len < sizeof(GpuUnregisterModuleRequest)) {
        return send_response(ctx->fd, GPU_CMD_UNREGISTER_MODULE, -1, NULL, 0);
    }

    GpuUnregisterModuleRequest req;
    memcpy(&req, payload, sizeof(req));

    int slot = (int)req.module_handle;
    if (slot < 0 || slot >= MAX_MODULES || !ctx->modules[slot].in_use) {
        return send_response(ctx->fd, GPU_CMD_UNREGISTER_MODULE, -1, NULL, 0);
    }

    /* Invalidate all functions from this module */
    for (int i = 0; i < MAX_FUNCTIONS; i++) {
        ctx->functions[i].in_use = 0; /* conservative: clear all */
    }

    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);
    cuModuleUnload(ctx->modules[slot].module);
    ctx->modules[slot].in_use = 0;

    LOG_DBG("CID %u: unregistered module slot %d", ctx->peer_cid, slot);

    return send_response(ctx->fd, GPU_CMD_UNREGISTER_MODULE, 0, NULL, 0);
}

static int handle_register_function(ConnectionCtx *ctx, const void *payload, uint32_t payload_len)
{
    if (payload_len < sizeof(GpuRegisterFunctionRequest)) {
        return send_response(ctx->fd, GPU_CMD_REGISTER_FUNCTION, -1, NULL, 0);
    }

    GpuRegisterFunctionRequest req;
    memcpy(&req, payload, sizeof(req));

    const char *device_name = (const char *)payload + sizeof(req);
    uint32_t name_space = payload_len - sizeof(req);

    if (req.device_name_len == 0 || req.device_name_len > name_space ||
        device_name[req.device_name_len - 1] != '\0') {
        LOG_ERR("CID %u: register_function: bad device_name_len %u",
                ctx->peer_cid, req.device_name_len);
        return send_response(ctx->fd, GPU_CMD_REGISTER_FUNCTION, -1, NULL, 0);
    }

    int mod_slot = (int)req.module_handle;
    if (mod_slot < 0 || mod_slot >= MAX_MODULES || !ctx->modules[mod_slot].in_use) {
        LOG_ERR("CID %u: register_function: invalid module handle %d",
                ctx->peer_cid, mod_slot);
        return send_response(ctx->fd, GPU_CMD_REGISTER_FUNCTION, -1, NULL, 0);
    }

    int func_slot = alloc_function_slot(ctx);
    if (func_slot < 0) {
        LOG_ERR("CID %u: register_function: no free function slots", ctx->peer_cid);
        return send_response(ctx->fd, GPU_CMD_REGISTER_FUNCTION, -1, NULL, 0);
    }

    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);

    CUfunction func;
    CUresult cr = cuModuleGetFunction(&func, ctx->modules[mod_slot].module, device_name);
    if (cr != CUDA_SUCCESS) {
        LOG_ERR("CID %u: cuModuleGetFunction('%s') failed (%d)",
                ctx->peer_cid, device_name, cr);
        return send_response(ctx->fd, GPU_CMD_REGISTER_FUNCTION, (int32_t)cr, NULL, 0);
    }

    FunctionSlot *fs = &ctx->functions[func_slot];
    fs->host_func_ptr = req.host_func_ptr;
    fs->cu_func = func;
    fs->in_use = 1;

    /*
     * Auto-set max dynamic shared memory to device optin limit.
     * ggml-cuda calls cudaFuncSetAttribute(MaxDynamicSharedMemorySize)
     * but the shim discards it (no-op stub). Without this, heavy MMQ
     * kernels needing >48KB shared memory fail with INVALID_VALUE (1).
     */
    {
        int shmem_optin = 0;
        CUresult shmem_cr = cuDeviceGetAttribute(
            &shmem_optin,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            0);
        if (shmem_cr == CUDA_SUCCESS && shmem_optin > 0) {
            cuFuncSetAttribute(func,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                shmem_optin);
        }
    }

    /*
     * Ask the driver what values the step takes (cuFuncGetParamInfo, CUDA 12.0+).
     * Without that we can't tell whether a guest sent them all, so refuse.
     */
    fs->num_params = 0;
    memset(fs->param_sizes, 0, sizeof(fs->param_sizes));
    memset(fs->param_offsets, 0, sizeof(fs->param_offsets));

    pfn_cuFuncGetParamInfo fnGetParamInfo = resolve_cuFuncGetParamInfo();
    uint32_t p = 0;
    size_t paramOffset, paramSize;
    while (fnGetParamInfo && p <= GPU_MAX_KERNEL_PARAMS &&
           fnGetParamInfo(func, p, &paramOffset, &paramSize) == CUDA_SUCCESS) {
        if (p < GPU_MAX_KERNEL_PARAMS) {
            fs->param_offsets[p] = (uint32_t)paramOffset;
            fs->param_sizes[p] = (uint32_t)paramSize;
        }
        p++;
    }
    if (!fnGetParamInfo || p > GPU_MAX_KERNEL_PARAMS) {
        LOG_ERR("CID %u: register_function '%s': %s", ctx->peer_cid, device_name,
                fnGetParamInfo ? "takes too many values" : "the driver can't say what values it takes");
        fs->in_use = 0;
        return send_response(ctx->fd, GPU_CMD_REGISTER_FUNCTION, CUDA_ERROR_NOT_SUPPORTED, NULL, 0);
    }
    fs->num_params = p;

    LOG_INFO("CID %u: registered function '%s' -> slot %d, %u params",
             ctx->peer_cid, device_name, func_slot, fs->num_params);

    GpuRegisterFunctionResponse resp;
    memset(&resp, 0, sizeof(resp));
    resp.num_params = fs->num_params;
    memcpy(resp.param_sizes, fs->param_sizes,
           fs->num_params * sizeof(uint32_t));
    memcpy(resp.param_offsets, fs->param_offsets,
           fs->num_params * sizeof(uint32_t));

    return send_response(ctx->fd, GPU_CMD_REGISTER_FUNCTION, 0,
                         &resp, sizeof(resp));
}

/* ----------------------------------------------------------------
 * Queries real kernel attributes from the GPU using the CUDA Driver API.
 * Called when the shim's cudaFuncGetAttributes triggers an RPC after
 * eagerly uploading the fat binary module.
 * ---------------------------------------------------------------- */

static int handle_func_get_attributes(ConnectionCtx *ctx,
                                       const void *payload,
                                       uint32_t payload_len)
{
    if (payload_len < sizeof(GpuFuncGetAttributesRequest)) {
        return send_response(ctx->fd, GPU_CMD_FUNC_GET_ATTRIBUTES, -1, NULL, 0);
    }

    GpuFuncGetAttributesRequest req;
    memcpy(&req, payload, sizeof(req));

    /* Find the function by host_func_ptr (same key used in register + launch) */
    FunctionSlot *fs = find_function(ctx, req.host_func_ptr);
    if (!fs) {
        LOG_ERR("CID %u: func_get_attributes: unknown func_ptr 0x%lx",
                ctx->peer_cid, (unsigned long)req.host_func_ptr);
        return send_response(ctx->fd, GPU_CMD_FUNC_GET_ATTRIBUTES,
                             (int32_t)cudaErrorInvalidDeviceFunction, NULL, 0);
    }

    /* Ensure CUDA context is current for Driver API calls */
    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);

    /* Query each attribute individually using Driver API.
     * cuFuncGetAttribute returns a single int per attribute. */
    GpuFuncGetAttributesResponse resp;
    memset(&resp, 0, sizeof(resp));

    int val = 0;

    cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_BINARY_VERSION, fs->cu_func);
    resp.binaryVersion = val;

    cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fs->cu_func);
    resp.maxThreadsPerBlock = val;

    cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_NUM_REGS, fs->cu_func);
    resp.numRegs = val;

    cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fs->cu_func);
    resp.sharedSizeBytes = val;

    cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, fs->cu_func);
    resp.constSizeBytes = val;

    cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fs->cu_func);
    resp.localSizeBytes = val;

    cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fs->cu_func);
    resp.maxDynamicSharedSizeBytes = val;

    cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, fs->cu_func);
    resp.preferredShmemCarveout = val;

    cuFuncGetAttribute(&val, CU_FUNC_ATTRIBUTE_PTX_VERSION, fs->cu_func);
    resp.ptxVersion = val;

    LOG_DBG("CID %u: func_get_attributes(0x%lx): binary=%d maxThreads=%d regs=%d shared=%d",
            ctx->peer_cid, (unsigned long)req.host_func_ptr,
            resp.binaryVersion, resp.maxThreadsPerBlock,
            resp.numRegs, resp.sharedSizeBytes);

    return send_response(ctx->fd, GPU_CMD_FUNC_GET_ATTRIBUTES, 0,
                         &resp, sizeof(resp));
}

/* ================================================================
 * cuBLAS lazy initialization and GEMM RPC handlers
 *
 * GQA (Grouped Query Attention) requires cublasGemmBatchedEx for Q×K
 * matrix multiplication — this is NOT covered by GGML_CUDA_FORCE_MMQ.
 * The shim sends GEMM parameters + device pointers via RPC, and the
 * daemon executes on the real GPU using the real cuBLAS library.
 * ================================================================ */

/* Lazy-initialize cuBLAS handle for this connection.
 * Called on first GEMM RPC — not at connection time, because cuBLAS
 * needs an active CUDA context which only exists after module load. */
static int ensure_cublas(ConnectionCtx *ctx)
{
    if (ctx->cublas_handle) return 0;

    /* Ensure correct CUDA context is active on this thread */
    if (ctx->cu_ctx)
        cuCtxSetCurrent(ctx->cu_ctx);

    cublasStatus_t cs = cublasCreate_v2(&ctx->cublas_handle);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        LOG_ERR("%s %s: cublasCreate_v2 failed (%d)",
                ctx->is_tcp ? "VM" : "CID",
                ctx->is_tcp ? ctx->vm_id : "vsock",
                (int)cs);
        ctx->cublas_handle = NULL;
        return -1;
    }

    LOG_INFO("%s %s: cuBLAS handle initialized",
             ctx->is_tcp ? "VM" : "CID",
             ctx->is_tcp ? ctx->vm_id : "vsock");
    return 0;
}

/* Lazy-initialize cuBLAS Lt handle for this connection.
 * Mirrors ensure_cublas() — called on first LT_MATMUL RPC. */
static int ensure_cublaslt(ConnectionCtx *ctx)
{
    if (ctx->cublaslt_handle) return 0;

    if (ctx->cu_ctx)
        cuCtxSetCurrent(ctx->cu_ctx);

    cublasStatus_t cs = cublasLtCreate(&ctx->cublaslt_handle);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        LOG_ERR("%s %s: cublasLtCreate failed (%d)",
                ctx->is_tcp ? "VM" : "CID",
                ctx->is_tcp ? ctx->vm_id : "vsock",
                (int)cs);
        ctx->cublaslt_handle = NULL;
        return -1;
    }

    LOG_INFO("%s %s: cuBLAS Lt handle initialized",
             ctx->is_tcp ? "VM" : "CID",
             ctx->is_tcp ? ctx->vm_id : "vsock");
    return 0;
}

/* ----------------------------------------------------------------
 * handle_cublas_lt_matmul (GPU_CMD_CUBLAS_LT_MATMUL = 0x58)
 *
 * Payload: GpuCublasLtMatmulRequest (fixed size, all params inline)
 *
 * Calls the real cublasLtMatmul on the host GPU. All layout params
 * are passed verbatim from the stub — no arithmetic, no interpretation.
 * The real cublasLtMatmul natively supports C≠D (fused bias-add).
 * ---------------------------------------------------------------- */
static int handle_cublas_lt_matmul(ConnectionCtx *ctx,
                                    const void *payload, uint32_t payload_len)
{
    if (payload_len < sizeof(GpuCublasLtMatmulRequest)) {
        return send_response(ctx->fd, GPU_CMD_CUBLAS_LT_MATMUL, -1, NULL, 0);
    }

    GpuCublasLtMatmulRequest req;
    memcpy(&req, payload, sizeof(req));

    if (req.batchCount <= 0 || req.batchCount > 65536) {
        LOG_ERR("CID %u: lt_matmul: invalid batchCount=%d",
                ctx->peer_cid, req.batchCount);
        return send_response(ctx->fd, GPU_CMD_CUBLAS_LT_MATMUL, -1, NULL, 0);
    }

    if (ensure_cublaslt(ctx) < 0) {
        return send_response(ctx->fd, GPU_CMD_CUBLAS_LT_MATMUL,
                             CUBLAS_STATUS_NOT_INITIALIZED, NULL, 0);
    }

    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);

    /* Sync to ensure preceding async kernel launches have completed
     * before cublasLt reads their output. */
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
        LOG_ERR("CID %u: lt_matmul: pre-GEMM sync failed (err=%d)",
                ctx->peer_cid, sync_err);
        return send_response(ctx->fd, GPU_CMD_CUBLAS_LT_MATMUL,
                             (int32_t)sync_err, NULL, 0);
    }

    /* Build operation descriptor from raw stored values */
    cublasLtMatmulDesc_t op_desc = NULL;
    cublasStatus_t cs = cublasLtMatmulDescCreate(
        &op_desc,
        (cublasComputeType_t)req.computeType,
        (cudaDataType_t)req.scaleType);

    if (cs != CUBLAS_STATUS_SUCCESS) {
        LOG_ERR("CID %u: lt_matmul: cublasLtMatmulDescCreate failed (%d)",
                ctx->peer_cid, (int)cs);
        return send_response(ctx->fd, GPU_CMD_CUBLAS_LT_MATMUL, (int32_t)cs, NULL, 0);
    }
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                   &req.transa, sizeof(req.transa));
    cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                   &req.transb, sizeof(req.transb));
    if (req.epilogue) {
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                       &req.epilogue, sizeof(req.epilogue));
    }
    if (req.bias_ptr) {
        void *bias_ptr = (void *)(uintptr_t)req.bias_ptr;
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                       &bias_ptr, sizeof(bias_ptr));
    }

    /* Build matrix layouts verbatim from raw stored rows/cols/ld/type.
     * No m/n/k derivation — cublasLtMatmul determines dimensions from
     * the layouts and transa/transb in the operation descriptor. */
    cublasLtMatrixLayout_t A_layout = NULL, B_layout = NULL,
                           C_layout = NULL, D_layout = NULL;

    cublasLtMatrixLayoutCreate(&A_layout, (cudaDataType_t)req.Atype,
                               req.A_rows, req.A_cols, req.lda);
    cublasLtMatrixLayoutCreate(&B_layout, (cudaDataType_t)req.Btype,
                               req.B_rows, req.B_cols, req.ldb);
    cublasLtMatrixLayoutCreate(&C_layout, (cudaDataType_t)req.Ctype,
                               req.C_rows, req.C_cols, req.ldc);
    cublasLtMatrixLayoutCreate(&D_layout, (cudaDataType_t)req.Dtype,
                               req.D_rows, req.D_cols, req.ldd);

    if (req.batchCount > 1) {
        cublasLtMatrixLayoutSetAttribute(A_layout,
            CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,          &req.batchCount, sizeof(int32_t));
        cublasLtMatrixLayoutSetAttribute(A_layout,
            CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &req.strideA,    sizeof(int64_t));
        cublasLtMatrixLayoutSetAttribute(B_layout,
            CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,          &req.batchCount, sizeof(int32_t));
        cublasLtMatrixLayoutSetAttribute(B_layout,
            CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &req.strideB,    sizeof(int64_t));
        cublasLtMatrixLayoutSetAttribute(C_layout,
            CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,          &req.batchCount, sizeof(int32_t));
        cublasLtMatrixLayoutSetAttribute(C_layout,
            CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &req.strideC,    sizeof(int64_t));
        cublasLtMatrixLayoutSetAttribute(D_layout,
            CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,          &req.batchCount, sizeof(int32_t));
        cublasLtMatrixLayoutSetAttribute(D_layout,
            CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &req.strideD,    sizeof(int64_t));
    }

    /* Plain GEMM — no epilogue. Use C_ptr for accumulator (standard addmm:
     * C=bias, beta=1). When epilogue=BIAS, C==D so this is also correct. */
    cs = cublasLtMatmul(
        ctx->cublaslt_handle, op_desc,
        req.alpha,
        (const void *)(uintptr_t)req.A_ptr, A_layout,
        (const void *)(uintptr_t)req.B_ptr, B_layout,
        req.beta,
        (const void *)(uintptr_t)req.C_ptr, C_layout,
        (void *)(uintptr_t)req.D_ptr,       D_layout,
        NULL, NULL, 0, 0);

    cudaDeviceSynchronize();

    /* Bias applied via EPILOGUE_BIAS in op_desc above. */

    if (A_layout) cublasLtMatrixLayoutDestroy(A_layout);
    if (B_layout) cublasLtMatrixLayoutDestroy(B_layout);
    if (C_layout) cublasLtMatrixLayoutDestroy(C_layout);
    if (D_layout) cublasLtMatrixLayoutDestroy(D_layout);
    if (op_desc)  cublasLtMatmulDescDestroy(op_desc);

    if (cs != CUBLAS_STATUS_SUCCESS) {
        LOG_ERR("CID %u: cublasLtMatmul failed: %d "
                "(Arows=%llu Acols=%llu Drows=%llu Dcols=%llu bc=%d)",
                ctx->peer_cid, (int)cs,
                (unsigned long long)req.A_rows, (unsigned long long)req.A_cols,
                (unsigned long long)req.D_rows, (unsigned long long)req.D_cols,
                req.batchCount);
    } else {
        LOG_DBG("CID %u: cublasLtMatmul OK "
                "(Arows=%llu Acols=%llu Drows=%llu Dcols=%llu bc=%d C%sD)",
                ctx->peer_cid,
                (unsigned long long)req.A_rows, (unsigned long long)req.A_cols,
                (unsigned long long)req.D_rows, (unsigned long long)req.D_cols,
                req.batchCount,
                (req.C_ptr == req.D_ptr) ? "==" : "!=");
    }

    return send_response(ctx->fd, GPU_CMD_CUBLAS_LT_MATMUL, (int32_t)cs, NULL, 0);
}

/* Determine scalar size (alpha/beta) from CUDA compute type */
static int cublas_scalar_size(int computeType)
{
    /* CUBLAS_COMPUTE_16F=64, 32F=68, 32F_FAST_16F=74, 64F=70 */
    switch (computeType) {
        case 64: return 2;  /* half */
        case 70: return 8;  /* double */
        default: return 4;  /* float (most common) */
    }
}

/* ----------------------------------------------------------------
 * handle_cublas_gemm_batched (GPU_CMD_CUBLAS_GEMM_BATCHED = 0x56)
 *
 * Payload: GpuCublasGemmBatchedRequest (fixed size, includes device
 *          addresses of A[], B[], C[] pointer arrays).
  *          Device pointer arrays passed directly to cuBLAS.
 * ---------------------------------------------------------------- */
static int handle_cublas_gemm_batched(ConnectionCtx *ctx,
                                       const void *payload, uint32_t payload_len)
{
    if (payload_len < sizeof(GpuCublasGemmBatchedRequest)) {
        LOG_ERR("CID %u: gemm_batched: payload too small (%u < %zu)",
                ctx->peer_cid, payload_len, sizeof(GpuCublasGemmBatchedRequest));
        return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_BATCHED, -1, NULL, 0);
    }

    GpuCublasGemmBatchedRequest req;
    memcpy(&req, payload, sizeof(req));

    int bc = req.batchCount;
    if (bc <= 0 || bc > 65536) {
        LOG_ERR("CID %u: gemm_batched: invalid batchCount=%d", ctx->peer_cid, bc);
        return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_BATCHED, -1, NULL, 0);
    }

    if (ensure_cublas(ctx) < 0) {
        return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_BATCHED,
                             CUBLAS_STATUS_NOT_INITIALIZED, NULL, 0);
    }

    /* The pointer arrays (A[], B[], C[]) are already in DEVICE memory —
     * cublasGemmBatchedEx expects device arrays of device pointers.
     * Pass the device addresses directly, no D2H copy needed. */

    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);

    /* Sync to ensure k_compute_batched_ptrs has finished writing
     * the pointer arrays before cuBLAS reads them. */
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
        LOG_ERR("CID %u: gemm_batched: pre-GEMM sync failed (err=%d)",
                ctx->peer_cid, sync_err);
        return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_BATCHED,
                             (int32_t)sync_err, NULL, 0);
    }

    LOG_DBG("CID %u: gemm_batched: m=%d n=%d k=%d bc=%d "
            "A_dev=%p B_dev=%p C_dev=%p",
            ctx->peer_cid, req.m, req.n, req.k, bc,
            (void *)(uintptr_t)req.A_array_dev,
            (void *)(uintptr_t)req.B_array_dev,
            (void *)(uintptr_t)req.C_array_dev);

    cublasStatus_t cs = cublasGemmBatchedEx(
        ctx->cublas_handle,
        (cublasOperation_t)req.transa,
        (cublasOperation_t)req.transb,
        req.m, req.n, req.k,
        req.alpha,
        (const void *const *)(uintptr_t)req.A_array_dev,
        (cudaDataType_t)req.Atype, req.lda,
        (const void *const *)(uintptr_t)req.B_array_dev,
        (cudaDataType_t)req.Btype, req.ldb,
        req.beta,
        (void *const *)(uintptr_t)req.C_array_dev,
        (cudaDataType_t)req.Ctype, req.ldc,
        bc,
        (cublasComputeType_t)req.computeType,
        (cublasGemmAlgo_t)req.algo);

    /* Sync to ensure GEMM completes before we respond */
    cudaError_t post_sync = cudaDeviceSynchronize();
    if (post_sync != cudaSuccess) {
        LOG_ERR("CID %u: gemm_batched: post-GEMM sync failed (err=%d)",
                ctx->peer_cid, post_sync);
        return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_BATCHED,
                             (int32_t)post_sync, NULL, 0);
    }

    if (cs != CUBLAS_STATUS_SUCCESS) {
        LOG_ERR("CID %u: cublasGemmBatchedEx failed: %d (m=%d n=%d k=%d bc=%d "
                "Atype=%d Ctype=%d compute=%d)",
                ctx->peer_cid, (int)cs, req.m, req.n, req.k, bc,
                req.Atype, req.Ctype, req.computeType);
    } else {
        LOG_DBG("CID %u: cublasGemmBatchedEx OK (m=%d n=%d k=%d bc=%d)",
                ctx->peer_cid, req.m, req.n, req.k, bc);
    }

    return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_BATCHED,
                         (int32_t)cs, NULL, 0);
}

/* ----------------------------------------------------------------
 * handle_cublas_gemm_strided (GPU_CMD_CUBLAS_GEMM_STRIDED = 0x57)
 *
 * Payload: GpuCublasGemmStridedRequest (fixed size, includes ptrs)
 * ---------------------------------------------------------------- */
static int handle_cublas_gemm_strided(ConnectionCtx *ctx,
                                       const void *payload, uint32_t payload_len)
{
    if (payload_len < sizeof(GpuCublasGemmStridedRequest)) {
        return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_STRIDED, -1, NULL, 0);
    }

    GpuCublasGemmStridedRequest req;
    memcpy(&req, payload, sizeof(req));

    if (req.batchCount <= 0 || req.batchCount > 65536) {
        return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_STRIDED, -1, NULL, 0);
    }

    /* Lazy-init cuBLAS */
    if (ensure_cublas(ctx) < 0) {
        return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_STRIDED,
                             CUBLAS_STATUS_NOT_INITIALIZED, NULL, 0);
    }

    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);

    /* Sync to ensure preceding async kernel launches have completed
     * before cuBLAS reads their output.  During graph replay, the shim
     * sends kernel RPCs that return immediately (async launch); without
     * this sync the GEMM can read stale data → corrupted output. */
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
        LOG_ERR("CID %u: gemm_strided: pre-GEMM sync failed (err=%d)",
                ctx->peer_cid, sync_err);
        return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_STRIDED,
                             (int32_t)sync_err, NULL, 0);
    }

    cublasStatus_t cs = cublasGemmStridedBatchedEx(
        ctx->cublas_handle,
        (cublasOperation_t)req.transa,
        (cublasOperation_t)req.transb,
        req.m, req.n, req.k,
        req.alpha,
        (const void *)(uintptr_t)req.A_ptr, (cudaDataType_t)req.Atype,
            req.lda, req.strideA,
        (const void *)(uintptr_t)req.B_ptr, (cudaDataType_t)req.Btype,
            req.ldb, req.strideB,
        req.beta,
        (void *)(uintptr_t)req.C_ptr, (cudaDataType_t)req.Ctype,
            req.ldc, req.strideC,
        req.batchCount,
        (cublasComputeType_t)req.computeType,
        (cublasGemmAlgo_t)req.algo);

    /* Sync to ensure GEMM completes before we respond */
    cudaDeviceSynchronize();

    if (cs != CUBLAS_STATUS_SUCCESS) {
        LOG_ERR("CID %u: cublasGemmStridedBatchedEx failed: %d (m=%d n=%d k=%d bc=%d)",
                ctx->peer_cid, (int)cs, req.m, req.n, req.k, req.batchCount);
    } else {
        LOG_DBG("CID %u: cublasGemmStridedBatchedEx OK (m=%d n=%d k=%d bc=%d)",
                ctx->peer_cid, req.m, req.n, req.k, req.batchCount);
    }

    return send_response(ctx->fd, GPU_CMD_CUBLAS_GEMM_STRIDED,
                         (int32_t)cs, NULL, 0);
}

/* ----------------------------------------------------------------
 * Queries real occupancy from the GPU using the CUDA Driver API.
 * Returns the maximum number of active blocks per SM for a given
 * kernel with the specified block size and shared memory usage.
 * ---------------------------------------------------------------- */

static int handle_occupancy_max_blocks(ConnectionCtx *ctx,
                                        const void *payload,
                                        uint32_t payload_len)
{
    if (payload_len < sizeof(GpuOccupancyMaxBlocksRequest)) {
        return send_response(ctx->fd, GPU_CMD_OCCUPANCY_MAX_BLOCKS, -1, NULL, 0);
    }

    GpuOccupancyMaxBlocksRequest req;
    memcpy(&req, payload, sizeof(req));

    /* Find the function — fall back to safe value if not found */
    FunctionSlot *fs = find_function(ctx, req.host_func_ptr);
    if (!fs) {
        GpuOccupancyMaxBlocksResponse resp = { .numBlocks = 1 };
        return send_response(ctx->fd, GPU_CMD_OCCUPANCY_MAX_BLOCKS, 0,
                             &resp, sizeof(resp));
    }

    /* Ensure CUDA context is current */
    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);

    int numBlocks = 0;
    CUresult cr = cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        &numBlocks, fs->cu_func, req.blockSize,
        (size_t)req.dynamicSMemSize, req.flags);

    if (cr != CUDA_SUCCESS) {
        LOG_ERR("CID %u: occupancy query failed (cr=%d), using fallback=1",
                ctx->peer_cid, cr);
        numBlocks = 1; /* safe fallback */
    }

    LOG_DBG("CID %u: occupancy_max_blocks(0x%lx, blockSize=%d): numBlocks=%d",
            ctx->peer_cid, (unsigned long)req.host_func_ptr,
            req.blockSize, numBlocks);

    GpuOccupancyMaxBlocksResponse resp = { .numBlocks = numBlocks };
    return send_response(ctx->fd, GPU_CMD_OCCUPANCY_MAX_BLOCKS, 0,
                         &resp, sizeof(resp));
}

/* ================================================================
 * Command handler — cudaFuncSetAttribute
 * ================================================================ */

static int handle_func_set_attribute(ConnectionCtx *ctx,
                                      const void *payload,
                                      uint32_t payload_len)
{
    if (payload_len < sizeof(GpuFuncSetAttributeRequest)) {
        return send_response(ctx->fd, GPU_CMD_FUNC_SET_ATTRIBUTE, -1, NULL, 0);
    }

    GpuFuncSetAttributeRequest req;
    memcpy(&req, payload, sizeof(req));

    FunctionSlot *fs = find_function(ctx, req.host_func_ptr);
    if (!fs) {
        LOG_ERR("CID %u: func_set_attribute: function 0x%lx not found",
                ctx->peer_cid, (unsigned long)req.host_func_ptr);
        return send_response(ctx->fd, GPU_CMD_FUNC_SET_ATTRIBUTE, -1, NULL, 0);
    }

    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);

    CUresult cr = cuFuncSetAttribute(fs->cu_func,
                                      (CUfunction_attribute)req.attr,
                                      req.value);

    LOG_DBG("CID %u: cuFuncSetAttribute(0x%lx, attr=%d, value=%d) -> %d",
            ctx->peer_cid, (unsigned long)req.host_func_ptr, req.attr, req.value, cr);

    return send_response(ctx->fd, GPU_CMD_FUNC_SET_ATTRIBUTE, (int32_t)cr,
                         NULL, 0);
}

/* ================================================================
 * Command handlers — forwarded stubs (thin proxy)
 * ================================================================ */

static int handle_stream_wait_event(ConnectionCtx *ctx,
                                     const void *payload,
                                     uint32_t payload_len)
{
    if (payload_len < sizeof(GpuStreamWaitEventRequest)) {
        return send_response(ctx->fd, GPU_CMD_STREAM_WAIT_EVENT, -1, NULL, 0);
    }

    GpuStreamWaitEventRequest req;
    memcpy(&req, payload, sizeof(req));

    cudaStream_t stream = resolve_stream(ctx, req.stream_handle);
    cudaEvent_t event = resolve_event(ctx, req.event_handle);
    if (!event) {
        LOG_ERR("CID %u: stream_wait_event: event 0x%lx not found",
                ctx->peer_cid, (unsigned long)req.event_handle);
        return send_response(ctx->fd, GPU_CMD_STREAM_WAIT_EVENT, -1, NULL, 0);
    }

    cudaError_t err = cudaStreamWaitEvent(stream, event, req.flags);
    return send_response(ctx->fd, GPU_CMD_STREAM_WAIT_EVENT, (int32_t)err, NULL, 0);
}

static int handle_get_last_error(ConnectionCtx *ctx,
                                  const void *payload,
                                  uint32_t payload_len)
{
    cudaError_t cuda_err;
    if (payload_len >= sizeof(int32_t)) {
        int32_t peek_flag;
        memcpy(&peek_flag, payload, sizeof(peek_flag));
        cuda_err = (peek_flag != 0) ? cudaPeekAtLastError() : cudaGetLastError();
    } else {
        cuda_err = cudaGetLastError();
    }

    GpuGetLastErrorResponse resp = { .error = (int32_t)cuda_err };
    return send_response(ctx->fd, GPU_CMD_GET_LAST_ERROR, 0,
                         &resp, sizeof(resp));
}

static int handle_ctx_synchronize(int fd)
{
    cudaError_t err = cudaDeviceSynchronize();
    return send_response(fd, GPU_CMD_CTX_SYNCHRONIZE, (int32_t)err, NULL, 0);
}

static int handle_device_reset(int fd)
{
    cudaError_t err = cudaDeviceReset();
    return send_response(fd, GPU_CMD_DEVICE_RESET, (int32_t)err, NULL, 0);
}

static int handle_set_device_flags(int fd, const void *payload, uint32_t payload_len)
{
    if (payload_len < sizeof(GpuSetDeviceFlagsRequest)) {
        return send_response(fd, GPU_CMD_SET_DEVICE_FLAGS, -1, NULL, 0);
    }

    GpuSetDeviceFlagsRequest req;
    memcpy(&req, payload, sizeof(req));

    cudaError_t err = cudaSetDeviceFlags(req.flags);
    return send_response(fd, GPU_CMD_SET_DEVICE_FLAGS, (int32_t)err, NULL, 0);
}

static int handle_cache_config(int fd, const void *payload, uint32_t payload_len)
{
    if (payload_len < sizeof(GpuCacheConfigRequest)) {
        return send_response(fd, GPU_CMD_CACHE_CONFIG, -1, NULL, 0);
    }

    GpuCacheConfigRequest req;
    memcpy(&req, payload, sizeof(req));

    cudaError_t err = cudaDeviceSetCacheConfig((enum cudaFuncCache)req.config);
    return send_response(fd, GPU_CMD_CACHE_CONFIG, (int32_t)err, NULL, 0);
}

/* ================================================================
 * Command handler — kernel launch
 * ================================================================ */

/* ----------------------------------------------------------------
 * Steps on their way
 *
 * The card gets steps of one stream back to back and keeps their order itself.
 * Everything else (copies, clearing, another stream, an answer) waits until they
 * are done, so it sees the same as if each step had been waited for.
 * The time limit counts for each step: from the moment the one before it was
 * seen to be done.
 * ---------------------------------------------------------------- */

static void steps_none_left(ConnectionCtx *ctx)
{
    ctx->steps_queued = 0;
    ctx->kernel_time_us += now_us() - ctx->steps_busy_us;
}

/* The oldest step is over the limit. This prevents a single VM from monopolizing the GPU. */
static void steps_timed_out(ConnectionCtx *ctx)
{
    LOG_ERR("CID %u: kernel TIMEOUT after %lu µs (limit=%lu µs)",
            ctx->peer_cid, (unsigned long)(now_us() - ctx->steps_turn_us),
            (unsigned long)g_kernel_timeout_us);
    ctx->kernel_timeouts++;
    steps_none_left(ctx);

    if (g_in_forked_worker) {
        /* Isolated worker: report the error, then terminate self.
         * Process exit releases ONLY this tenant's context — co-tenants
         * on the GPU are untouched (unlike a global cudaDeviceReset).
         * Sent even if nobody waits for an answer yet: the guest reads it as the
         * answer to its next command that waits. */
        send_response(ctx->fd, GPU_CMD_LAUNCH_KERNEL, CUDA_ERROR_LAUNCH_TIMEOUT, NULL, 0);
        cleanup_connection(ctx);
        close(ctx->fd);
        _exit(GPU_EX_KERNEL_TIMEOUT);
    }

    /* Threaded (single-tenant legacy) path: global reset. */
    ctx->late_error = CUDA_ERROR_LAUNCH_TIMEOUT;
    if (ctx->cu_ctx) {
        cuCtxSetCurrent(ctx->cu_ctx);
        cudaDeviceReset();
        cuCtxDestroy(ctx->cu_ctx);
        ctx->cu_ctx = NULL;
        ctx->step_events = 0;   /* gone with the context */
    }
}

/* Take the finished steps off the row and check the time limit. Doesn't wait. */
static void steps_progress(ConnectionCtx *ctx)
{
    ctx->steps_looked_us = now_us();
    while (ctx->steps_queued) {
        CUresult cr = cuEventQuery(ctx->step_end[ctx->steps_first]);
        if (cr == CUDA_ERROR_NOT_READY) {
            if (now_us() - ctx->steps_turn_us >= g_kernel_timeout_us) steps_timed_out(ctx);
            return;
        }
        if (cr != CUDA_SUCCESS) {   /* a step failed, and with it all after it */
            if (!ctx->late_error) ctx->late_error = (int32_t)cr;
            steps_none_left(ctx);
            return;
        }
        ctx->steps_first = (ctx->steps_first + 1) % MAX_QUEUED;
        ctx->steps_turn_us = now_us();
        if (ctx->steps_queued == 1) steps_none_left(ctx);
        else ctx->steps_queued--;
    }
}

/* Wait until at least one more step is done.
 * Most steps of an AI model end within microseconds, and even the shortest sleep costs
 * far more than that. So look again at once at first, then sleep for an eighth of the
 * time waited so far: a long step costs little processor time, and no step waits much
 * longer than it runs. */
static void steps_wait_one(ConnectionCtx *ctx)
{
    uint32_t before = ctx->steps_queued;
    uint64_t t0 = now_us();
    while (ctx->steps_queued && ctx->steps_queued == before) {
        steps_progress(ctx);
        uint64_t waited = now_us() - t0;
        if (waited > 200 && ctx->steps_queued == before) {
            uint64_t nap = waited / 8;
            usleep(nap < 1000 ? (useconds_t)nap : 1000);
        }
    }
}

static void steps_wait(ConnectionCtx *ctx)
{
    while (ctx->steps_queued) steps_wait_one(ctx);
}

/* Mark the end of the step just handed to the card. */
static CUresult steps_add(ConnectionCtx *ctx, CUstream stream, uint64_t started)
{
    CUresult cr;
    if (!ctx->step_events) {
        for (int i = 0; i < MAX_QUEUED; i++) {
            cr = cuEventCreate(&ctx->step_end[i], CU_EVENT_DISABLE_TIMING);
            if (cr != CUDA_SUCCESS) return cr;
        }
        ctx->step_events = 1;
    }
    cr = cuEventRecord(ctx->step_end[(ctx->steps_first + ctx->steps_queued) % MAX_QUEUED], stream);
    if (cr != CUDA_SUCCESS) return cr;
    if (ctx->steps_queued++ == 0) {
        ctx->steps_stream = stream;
        ctx->steps_turn_us = ctx->steps_busy_us = started;
    }
    return CUDA_SUCCESS;
}

/* Read from the guest and look at the steps every millisecond, whether or not bytes
 * arrive. A guest must not escape the time limit by sending half a message, by
 * sending a long one in tiny pieces, or by sending many short ones. */
static int read_watched(ConnectionCtx *ctx, void *buf, size_t len)
{
    size_t done = 0;
    while (done < len) {
        if (ctx->steps_queued) {
            struct pollfd p = { .fd = ctx->fd, .events = POLLIN };
            int ready = poll(&p, 1, 1);
            if (now_us() - ctx->steps_looked_us >= 1000) steps_progress(ctx);
            if (ready <= 0) continue;
        }
        ssize_t n = read(ctx->fd, (char *)buf + done, len - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        done += n;
    }
    return 0;
}

/* Answer a launch, or keep its error for the next command that waits. */
static int launch_answer(ConnectionCtx *ctx, int32_t status)
{
    if (!ctx->no_answer) return send_response(ctx->fd, GPU_CMD_LAUNCH_KERNEL, status, NULL, 0);
    if (status != 0 && ctx->late_error == 0)
        ctx->late_error = status > 0 ? status : cudaErrorUnknown;
    return 0;
}

/* Commands whose result a program needs before it goes on. */
static int cmd_waits(uint8_t cmd)
{
    switch (cmd) {
    case GPU_CMD_LAUNCH_KERNEL:
    case GPU_CMD_MEMCPY:
    case GPU_CMD_MEMCPY_2D:
    case GPU_CMD_DEVICE_SYNCHRONIZE:
    case GPU_CMD_STREAM_SYNCHRONIZE:
    case GPU_CMD_EVENT_SYNCHRONIZE:
    case GPU_CMD_CTX_SYNCHRONIZE:
        return 1;
    default:
        return 0;
    }
}

static int handle_launch_kernel(ConnectionCtx *ctx, const void *payload, uint32_t payload_len)
{
    if (payload_len < sizeof(GpuLaunchKernelRequest)) {
        return launch_answer(ctx, -1);
    }

    GpuLaunchKernelRequest req;
    memcpy(&req, payload, sizeof(req));

    const uint8_t *args_data = (const uint8_t *)payload + sizeof(req);
    uint32_t args_space = payload_len - sizeof(req);

    if (req.args_total_size > args_space) {
        LOG_ERR("CID %u: launch_kernel: args truncated (%u > %u)",
                ctx->peer_cid, req.args_total_size, args_space);
        return launch_answer(ctx, -1);
    }

    FunctionSlot *fs = find_function(ctx, req.host_func_ptr);
    if (!fs) {
        LOG_ERR("CID %u: launch_kernel: unknown function ptr 0x%lx",
                ctx->peer_cid, (unsigned long)req.host_func_ptr);
        return launch_answer(ctx, -1);
    }

    /* The driver reads every value of the step from our memory, so all must have been sent. */
    uint64_t needed = 0;
    for (uint32_t i = 0; i < fs->num_params; i++) needed += fs->param_sizes[i];
    if (req.num_params != fs->num_params || req.args_total_size != needed) {
        LOG_ERR("CID %u: launch_kernel: %u values in %u bytes, the step has %u in %lu",
                ctx->peer_cid, req.num_params, req.args_total_size,
                fs->num_params, (unsigned long)needed);
        return launch_answer(ctx, -1);
    }

    if (ctx->cu_ctx) cuCtxSetCurrent(ctx->cu_ctx);

    /* Sync to ensure preceding async work has completed before we launch.
     * NOTE: With single-channel mode (driver shim delegating through the
     * runtime shim's connection), both API layers share one ConnectionCtx,
     * so CUDA stream ordering within the connection handles correctness.
     * This sync remains as a safety net for multi-client scenarios and
     * legacy dual-channel mode (where it prevents cross-connection races). */
    {
        /* Only steps of this stream may be on their way, and the card keeps their order. */
        CUstream stream = (CUstream)resolve_stream(ctx, req.stream_handle);
        steps_progress(ctx);
        while (ctx->steps_queued == MAX_QUEUED) steps_wait_one(ctx);
        if (ctx->steps_queued && ctx->steps_stream != stream) steps_wait(ctx);

        cudaError_t sync_err = ctx->steps_queued ? cudaSuccess : cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
            LOG_ERR("CID %u: launch_kernel: pre-launch sync failed (err=%d)",
                    ctx->peer_cid, sync_err);
            return launch_answer(ctx, (int32_t)sync_err);
        }
    }

    /*
     * Build the void* args[] array for cuLaunchKernel.
     * The shim serialized each parameter value contiguously.
     * We reconstruct pointers into that buffer.
     */
    void *kernel_params[GPU_MAX_KERNEL_PARAMS];
    uint32_t offset = 0;

    for (uint32_t i = 0; i < fs->num_params; i++) {
        kernel_params[i] = (void *)(args_data + offset);
        offset += fs->param_sizes[i];
    }

    /* Resolve stream */
    CUstream cu_stream = (CUstream)resolve_stream(ctx, req.stream_handle);

    #if 0 /* DIAG: disabled for performance — re-enable for debugging only */
    /* === DIAGNOSTIC: validate context, function, and stream before launch === */
    {
        CUcontext cur_ctx = NULL;
        CUresult diag_cr = cuCtxGetCurrent(&cur_ctx);
        LOG_INFO("CID %u: DIAG launch pre-check: cuCtxGetCurrent=%d cur_ctx=%p ctx->cu_ctx=%p",
                 ctx->peer_cid, diag_cr, (void *)cur_ctx, (void *)ctx->cu_ctx);

        /* Verify CUfunction is valid by querying an attribute */
        int diag_regs = -1;
        CUresult func_cr = cuFuncGetAttribute(&diag_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fs->cu_func);
        LOG_INFO("CID %u: DIAG func check: cu_func=%p GetAttribute(NUM_REGS)=%d regs=%d "
                 "host_ptr=0x%lx stream_req=0x%lx cu_stream=%p",
                 ctx->peer_cid, (void *)fs->cu_func, func_cr, diag_regs,
                 (unsigned long)req.host_func_ptr,
                 (unsigned long)req.stream_handle,
                 (void *)cu_stream);

        /* Also check if primary context is active */
        CUcontext primary_ctx = NULL;
        unsigned int pctx_flags = 0;
        int pctx_active = 0;
        CUdevice diag_dev;
        cuDeviceGet(&diag_dev, 0);
        CUresult pctx_cr = cuDevicePrimaryCtxGetState(diag_dev, &pctx_flags, &pctx_active);
        cuDevicePrimaryCtxRetain(&primary_ctx, diag_dev);
        LOG_INFO("CID %u: DIAG primary ctx: state_cr=%d flags=%u active=%d "
                 "primary=%p matches_cur=%d matches_stored=%d",
                 ctx->peer_cid, pctx_cr, pctx_flags, pctx_active,
                 (void *)primary_ctx,
                 (primary_ctx == cur_ctx),
                 (primary_ctx == ctx->cu_ctx));
        cuDevicePrimaryCtxRelease(diag_dev);  /* Balance the retain */
    }
    /* === END DIAGNOSTIC === */
    #endif

    uint64_t t0 = now_us();

    CUresult cr = cuLaunchKernel(
        fs->cu_func,
        req.grid_dim_x, req.grid_dim_y, req.grid_dim_z,
        req.block_dim_x, req.block_dim_y, req.block_dim_z,
        (unsigned int)req.shared_mem_bytes,
        cu_stream,
        kernel_params,
        NULL  /* extra — unused when kernel_params is provided */
    );

    ctx->kernel_launches++;

    /* With a time limit the step's end is watched. Without one (-t 0) nothing is. */
    if (cr == CUDA_SUCCESS && g_kernel_timeout_us > 0) {
        cr = steps_add(ctx, cu_stream, t0);
        if (cr == CUDA_SUCCESS && !ctx->no_answer) {
            steps_wait(ctx);
            cr = (CUresult)ctx->late_error;
            ctx->late_error = 0;
        }
    }

    uint64_t elapsed = now_us() - t0;
    if (g_kernel_timeout_us == 0) ctx->kernel_time_us += elapsed;

    LOG_DBG("CID %u: cuLaunchKernel(func=0x%lx, grid=[%u,%u,%u], block=[%u,%u,%u]) "
            "-> %d (%lu µs)",
            ctx->peer_cid, (unsigned long)req.host_func_ptr,
            req.grid_dim_x, req.grid_dim_y, req.grid_dim_z,
            req.block_dim_x, req.block_dim_y, req.block_dim_z,
            cr, (unsigned long)elapsed);

    return launch_answer(ctx, (int32_t)cr);
}

/* ================================================================
 * Command handlers — stream operations
 * ================================================================ */

static int handle_stream_create(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    GpuStreamCreateRequest req = { .flags = 0 };
    if (len >= sizeof(req))
        memcpy(&req, payload, sizeof(req));

    int slot = alloc_stream_slot(ctx);
    if (slot < 0) {
        LOG_ERR("CID %u: stream_create: no free stream slots", ctx->peer_cid);
        return send_response(ctx->fd, GPU_CMD_STREAM_CREATE, -1, NULL, 0);
    }

    cudaStream_t stream;
    cudaError_t err = cudaStreamCreateWithFlags(&stream, req.flags);

    if (err == cudaSuccess) {
        ctx->streams[slot].stream = stream;
        ctx->streams[slot].in_use = 1;

        LOG_DBG("CID %u: cudaStreamCreate -> slot %d, handle %p",
                ctx->peer_cid, slot, (void *)stream);

        GpuStreamCreateResponse resp = {
            .stream_handle = (uint64_t)(uintptr_t)stream,
        };
        return send_response(ctx->fd, GPU_CMD_STREAM_CREATE, 0,
                             &resp, sizeof(resp));
    }

    return send_response(ctx->fd, GPU_CMD_STREAM_CREATE, (int32_t)err, NULL, 0);
}

static int handle_stream_destroy(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    if (len < sizeof(GpuStreamDestroyRequest)) {
        return send_response(ctx->fd, GPU_CMD_STREAM_DESTROY, -1, NULL, 0);
    }

    GpuStreamDestroyRequest req;
    memcpy(&req, payload, sizeof(req));

    StreamSlot *s = find_stream(ctx, req.stream_handle);
    if (!s) {
        return send_response(ctx->fd, GPU_CMD_STREAM_DESTROY, -1, NULL, 0);
    }

    cudaError_t err = cudaStreamDestroy(s->stream);
    s->in_use = 0;

    LOG_DBG("CID %u: cudaStreamDestroy(%p) -> %d",
            ctx->peer_cid, (void *)s->stream, err);

    return send_response(ctx->fd, GPU_CMD_STREAM_DESTROY, (int32_t)err, NULL, 0);
}

static int handle_stream_synchronize(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    if (len < sizeof(GpuStreamSynchronizeRequest)) {
        return send_response(ctx->fd, GPU_CMD_STREAM_SYNCHRONIZE, -1, NULL, 0);
    }

    GpuStreamSynchronizeRequest req;
    memcpy(&req, payload, sizeof(req));

    cudaStream_t stream = resolve_stream(ctx, req.stream_handle);
    cudaError_t err = cudaStreamSynchronize(stream);

    return send_response(ctx->fd, GPU_CMD_STREAM_SYNCHRONIZE, (int32_t)err, NULL, 0);
}

/* ================================================================
 * Command handlers — event operations
 * ================================================================ */

static int handle_event_create(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    GpuEventCreateRequest req = { .flags = 0 };
    if (len >= sizeof(req))
        memcpy(&req, payload, sizeof(req));

    int slot = alloc_event_slot(ctx);
    if (slot < 0) {
        LOG_ERR("CID %u: event_create: no free event slots", ctx->peer_cid);
        return send_response(ctx->fd, GPU_CMD_EVENT_CREATE, -1, NULL, 0);
    }

    cudaEvent_t event;
    cudaError_t err = cudaEventCreateWithFlags(&event, req.flags);

    if (err == cudaSuccess) {
        ctx->events[slot].event = event;
        ctx->events[slot].in_use = 1;

        LOG_DBG("CID %u: cudaEventCreate -> slot %d, handle %p",
                ctx->peer_cid, slot, (void *)event);

        GpuEventCreateResponse resp = {
            .event_handle = (uint64_t)(uintptr_t)event,
        };
        return send_response(ctx->fd, GPU_CMD_EVENT_CREATE, 0,
                             &resp, sizeof(resp));
    }

    return send_response(ctx->fd, GPU_CMD_EVENT_CREATE, (int32_t)err, NULL, 0);
}

static int handle_event_destroy(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    if (len < sizeof(GpuEventDestroyRequest)) {
        return send_response(ctx->fd, GPU_CMD_EVENT_DESTROY, -1, NULL, 0);
    }

    GpuEventDestroyRequest req;
    memcpy(&req, payload, sizeof(req));

    EventSlot *e = find_event(ctx, req.event_handle);
    if (!e) {
        return send_response(ctx->fd, GPU_CMD_EVENT_DESTROY, -1, NULL, 0);
    }

    cudaError_t err = cudaEventDestroy(e->event);
    e->in_use = 0;

    return send_response(ctx->fd, GPU_CMD_EVENT_DESTROY, (int32_t)err, NULL, 0);
}

static int handle_event_record(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    if (len < sizeof(GpuEventRecordRequest)) {
        return send_response(ctx->fd, GPU_CMD_EVENT_RECORD, -1, NULL, 0);
    }

    GpuEventRecordRequest req;
    memcpy(&req, payload, sizeof(req));

    cudaEvent_t event = resolve_event(ctx, req.event_handle);
    if (!event) {
        return send_response(ctx->fd, GPU_CMD_EVENT_RECORD, -1, NULL, 0);
    }

    cudaStream_t stream = resolve_stream(ctx, req.stream_handle);
    cudaError_t err = cudaEventRecord(event, stream);

    return send_response(ctx->fd, GPU_CMD_EVENT_RECORD, (int32_t)err, NULL, 0);
}

static int handle_event_synchronize(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    if (len < sizeof(GpuEventSynchronizeRequest)) {
        return send_response(ctx->fd, GPU_CMD_EVENT_SYNCHRONIZE, -1, NULL, 0);
    }

    GpuEventSynchronizeRequest req;
    memcpy(&req, payload, sizeof(req));

    cudaEvent_t event = resolve_event(ctx, req.event_handle);
    if (!event) {
        return send_response(ctx->fd, GPU_CMD_EVENT_SYNCHRONIZE, -1, NULL, 0);
    }

    cudaError_t err = cudaEventSynchronize(event);
    return send_response(ctx->fd, GPU_CMD_EVENT_SYNCHRONIZE, (int32_t)err, NULL, 0);
}

static int handle_event_elapsed_time(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    if (len < sizeof(GpuEventElapsedTimeRequest)) {
        return send_response(ctx->fd, GPU_CMD_EVENT_ELAPSED_TIME, -1, NULL, 0);
    }

    GpuEventElapsedTimeRequest req;
    memcpy(&req, payload, sizeof(req));

    cudaEvent_t start = resolve_event(ctx, req.start_handle);
    cudaEvent_t end   = resolve_event(ctx, req.end_handle);
    if (!start || !end) {
        return send_response(ctx->fd, GPU_CMD_EVENT_ELAPSED_TIME, -1, NULL, 0);
    }

    float ms = 0.0f;
    cudaError_t err = cudaEventElapsedTime(&ms, start, end);

    GpuEventElapsedTimeResponse resp = { .milliseconds = ms };
    return send_response(ctx->fd, GPU_CMD_EVENT_ELAPSED_TIME, (int32_t)err,
                         &resp, sizeof(resp));
}

/* ================================================================
 * Command handlers — resource management (quotas, metering)
 * ================================================================ */

static int handle_set_memory_quota(ConnectionCtx *ctx, const void *payload, uint32_t len)
{
    (void)payload; (void)len;

    /* DENIED unconditionally. Quota's single source of truth is the host-side
     * token/CID registry, resolved at HELLO (see Session 21-22). This verb
     * arrives on the tenant's own shim connection — honoring it would let a
     * guest raise or clear its own VRAM quota (quota_bytes=0 = unlimited),
     * bypassing per-tenant enforcement and the MEM_GET_INFO clamp. No shim or
     * node-agent sender exists; the verb is a pre-registry remnant kept only
     * for wire compatibility. Logged as a security event: any occurrence in
     * production is a guest probing the protocol. */
    LOG_ERR("CID %u VM %s: SET_MEMORY_QUOTA DENIED — quota is host-controlled "
            "(registry); in-guest quota modification attempt",
            ctx->peer_cid, ctx->vm_id[0] ? ctx->vm_id : "unknown");
    return send_response(ctx->fd, GPU_CMD_SET_MEMORY_QUOTA, -1, NULL, 0);
}

static int handle_get_usage_stats(ConnectionCtx *ctx)
{
    GpuUsageStatsResponse resp = {
        .memory_allocated = ctx->memory_allocated,
        .memory_quota     = ctx->memory_quota,
        .peak_memory      = ctx->peak_memory,
        .total_alloc_bytes = ctx->total_alloc_bytes,
        .kernel_launches  = ctx->kernel_launches,
        .kernel_timeouts  = ctx->kernel_timeouts,
        .kernel_time_us   = ctx->kernel_time_us,
        .connect_time_us  = now_us() - ctx->connect_time_us,
    };

    LOG_DBG("CID %u: usage stats — mem=%lu/%lu peak=%lu kernels=%u "
            "timeouts=%u ktime=%lu µs uptime=%lu µs",
            ctx->peer_cid,
            (unsigned long)resp.memory_allocated,
            (unsigned long)resp.memory_quota,
            (unsigned long)resp.peak_memory,
            resp.kernel_launches,
            resp.kernel_timeouts,
            (unsigned long)resp.kernel_time_us,
            (unsigned long)resp.connect_time_us);

    return send_response(ctx->fd, GPU_CMD_GET_USAGE_STATS, 0,
                         &resp, sizeof(resp));
}

/* ================================================================
 * CUDA Driver API handlers (Phase 2 — Ollama / ML framework support)
 *
 * These handle requests from the Driver API shim (libcuda.so.1) which
 * is dlopen'd by Ollama, llama.cpp, vLLM, and other ML frameworks.
 * ================================================================ */

/* Programs compare the driver's release with the oldest they support, so the guest is told the
 * real one. Only NVIDIA's management library knows it, on Linux and WSL. */
static int handle_get_driver_release(int fd)
{
    typedef int (*nvml_text_fn)(char *, unsigned int);
    GpuDriverReleaseResponse resp;
    memset(&resp, 0, sizeof(resp));
    int err = -1;

    void *nvml = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (nvml) {
        int (*init)(void) = (int (*)(void))dlsym(nvml, "nvmlInit_v2");
        int (*shutdown_nvml)(void) = (int (*)(void))dlsym(nvml, "nvmlShutdown");
        nvml_text_fn driver = (nvml_text_fn)dlsym(nvml, "nvmlSystemGetDriverVersion");
        nvml_text_fn library = (nvml_text_fn)dlsym(nvml, "nvmlSystemGetNVMLVersion");
        if (init && shutdown_nvml && driver && library && init() == 0) {
            if (driver(resp.driver, sizeof(resp.driver)) == 0 &&
                library(resp.nvml, sizeof(resp.nvml)) == 0)
                err = 0;
            shutdown_nvml();
        }
        dlclose(nvml);
    }
    if (err) LOG_ERR("The release of the NVIDIA driver can't be read (libnvidia-ml.so.1)");
    return send_response(fd, GPU_CMD_GET_DRIVER_RELEASE, err, &resp, sizeof(resp));
}

static int handle_get_driver_version(int fd)
{
    int version = 0;
    CUresult cr = cuDriverGetVersion(&version);
    GpuDriverVersionResponse resp = { .version = (int32_t)version };
    return send_response(fd, GPU_CMD_GET_DRIVER_VERSION,
                         (int32_t)cr, &resp, sizeof(resp));
}

static int handle_get_device_uuid(int fd, const void *payload, uint32_t len)
{
    GpuDeviceUuidRequest req;
    if (len < sizeof(req))
        return send_response(fd, GPU_CMD_GET_DEVICE_UUID, -1, NULL, 0);
    memcpy(&req, payload, sizeof(req));

    CUdevice dev;
    CUresult cr = cuDeviceGet(&dev, req.device);
    if (cr != CUDA_SUCCESS)
        return send_response(fd, GPU_CMD_GET_DEVICE_UUID, (int32_t)cr, NULL, 0);

    CUuuid uuid;
    cr = cuDeviceGetUuid(&uuid, dev);
    GpuDeviceUuidResponse resp;
    memcpy(resp.uuid, uuid.bytes, 16);
    return send_response(fd, GPU_CMD_GET_DEVICE_UUID,
                         (int32_t)cr, &resp, sizeof(resp));
}

static int handle_ctx_create(int fd, const void *payload, uint32_t len)
{
    GpuCtxCreateRequest req;
    if (len < sizeof(req))
        return send_response(fd, GPU_CMD_CTX_CREATE, -1, NULL, 0);
    memcpy(&req, payload, sizeof(req));

    /* Use cudaSetDevice as implicit context creation —
     * the CUDA runtime manages contexts per-device. */
    cudaError_t err = cudaSetDevice(req.device);
    GpuCtxCreateResponse resp = {
        .ctx_handle = (uint64_t)(uintptr_t)(req.device + 1) /* non-null opaque */
    };
    return send_response(fd, GPU_CMD_CTX_CREATE,
                         (int32_t)err, &resp, sizeof(resp));
}

static int handle_mem_get_info(ConnectionCtx *ctx)
{
    size_t free_mem = 0, total_mem = 0;
    cudaError_t err = cudaMemGetInfo(&free_mem, &total_mem);

    /* Present the tenant's quota as the device capacity (MIG semantics).
     * Planners (Ollama's offload estimator via NVML, ggml via cuMemGetInfo)
     * must see the same boundary handle_malloc enforces — otherwise they
     * plan loads that enforcement kills mid-load ("it said it fits").
     * Also closes a side channel: physical `free` is a live gauge of
     * co-tenant VRAM activity. quota==0 (unlimited) keeps raw values. */
    if (err == cudaSuccess && ctx->memory_quota > 0) {
        uint64_t vm_used = quota_vm_total(ctx->vm_id);
        uint64_t q       = ctx->memory_quota;
        uint64_t q_free  = (vm_used < q) ? (q - vm_used) : 0;
        if ((uint64_t)total_mem > q)      total_mem = (size_t)q;
        if ((uint64_t)free_mem  > q_free) free_mem  = (size_t)q_free;
    }

    GpuMemInfoResponse resp = {
        .free  = (uint64_t)free_mem,
        .total = (uint64_t)total_mem,
    };
    return send_response(ctx->fd, GPU_CMD_MEM_GET_INFO,
                         (int32_t)err, &resp, sizeof(resp));
}

static int handle_ctx_destroy(int fd)
{
    /* No-op — context cleanup happens per-connection in cleanup_connection() */
    return send_response(fd, GPU_CMD_CTX_DESTROY, 0, NULL, 0);
}

/* ================================================================
 * Per-connection handler (one thread per VM)
 * ================================================================ */

static void *connection_handler(void *arg)
{
    ConnectionCtx *ctx = (ConnectionCtx *)arg;
    int fd = ctx->fd;
    unsigned int cid = ctx->peer_cid;

    LOG_INFO("%s %u connected",
             ctx->is_tcp ? "TCP client" : "VM CID", cid);

    ctx->connect_time_us = now_us();

    /* Allocate a reusable payload buffer */
    size_t buf_cap = 4096;
    void *buf = malloc(buf_cap);
    if (!buf) {
        LOG_ERR("CID %u: malloc failed", cid);
        goto done;
    }

    while (g_running) {
        /* Re-arm TCP_QUICKACK each iteration (Linux resets per-operation) */
        if (ctx->is_tcp) {
            int qa = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &qa, sizeof(qa));
        }

        /* Read request header */
        GpuProxyHeader hdr;
        if (read_watched(ctx, &hdr, sizeof(hdr)) < 0) {
            LOG_DBG("CID %u: connection closed", cid);
            break;
        }

        if (hdr.magic != GPU_PROXY_MAGIC) {
            LOG_ERR("CID %u: bad magic 0x%08x", cid, hdr.magic);
            break;
        }

        /* Before login only a login may come, so set aside no more memory than that needs. */
        if (hdr.payload_len > (ctx->logged_in ? GPU_PROXY_MAX_PAYLOAD : sizeof(GpuHelloRequest))) {
            LOG_ERR("CID %u: payload too large (%u bytes)", cid, hdr.payload_len);
            break;
        }

        /* Read payload */
        if (hdr.payload_len > 0) {
            if (hdr.payload_len > buf_cap) {
                buf_cap = hdr.payload_len;
                void *newbuf = realloc(buf, buf_cap);
                if (!newbuf) {
                    LOG_ERR("CID %u: realloc failed for %u bytes", cid, hdr.payload_len);
                    break;
                }
                buf = newbuf;
            }
            if (read_watched(ctx, buf, hdr.payload_len) < 0) {
                LOG_ERR("CID %u: failed to read payload", cid);
                break;
            }
        }

        /* Login comes first and only once: it decides who this is and what the
         * limits are, so it can't be skipped or changed afterwards. */
        if ((hdr.cmd == GPU_CMD_HELLO) == ctx->logged_in) {
            LOG_ERR("CID %u: command 0x%02x %s login — disconnecting", cid, hdr.cmd,
                    ctx->logged_in ? "is a second" : "before");
            send_response(fd, hdr.cmd, -1, NULL, 0);
            break;
        }

        ctx->no_answer = hdr.cmd == GPU_CMD_LAUNCH_KERNEL && (hdr.flags & GPU_FLAG_NO_ANSWER);
        if (!ctx->no_answer) {
            steps_wait(ctx);
            ctx->answers++;
            if (ctx->late_error && cmd_waits(hdr.cmd)) {
                /* Not carried out: it may depend on the step that failed. */
                int32_t err = ctx->late_error;
                ctx->late_error = 0;
                if (send_response(fd, hdr.cmd, err, NULL, 0) < 0) break;
                continue;
            }
        }

        /* Dispatch */
        int rc = 0;
        switch (hdr.cmd) {
        case GPU_CMD_HELLO:
            rc = handle_hello(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_GET_DEVICE_COUNT:
            rc = handle_get_device_count(fd);
            break;
        case GPU_CMD_GET_DEVICE_PROPERTIES:
            rc = handle_get_device_properties(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_SET_DEVICE:
            rc = handle_set_device(fd, buf, hdr.payload_len);
            break;
        case GPU_CMD_MALLOC:
            rc = handle_malloc(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_FREE:
            rc = handle_free(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_MEMCPY:
            rc = handle_memcpy(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_MEMCPY_2D:
            rc = handle_memcpy_2d(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_MEMSET:
            rc = handle_memset(fd, buf, hdr.payload_len);
            break;
        case GPU_CMD_DEVICE_SYNCHRONIZE:
            rc = handle_device_synchronize(fd);
            break;

        /* Module / function registration */
        case GPU_CMD_REGISTER_MODULE:
            rc = handle_register_module(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_UNREGISTER_MODULE:
            rc = handle_unregister_module(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_REGISTER_FUNCTION:
            rc = handle_register_function(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_FUNC_GET_ATTRIBUTES:
            rc = handle_func_get_attributes(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_OCCUPANCY_MAX_BLOCKS:
            rc = handle_occupancy_max_blocks(ctx, buf, hdr.payload_len);
            break;

        case GPU_CMD_FUNC_SET_ATTRIBUTE:
            rc = handle_func_set_attribute(ctx, buf, hdr.payload_len);
            break;

        /* Kernel launch */
        case GPU_CMD_LAUNCH_KERNEL:
            rc = handle_launch_kernel(ctx, buf, hdr.payload_len);
            break;

        /* Stream operations */
        case GPU_CMD_STREAM_CREATE:
            rc = handle_stream_create(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_STREAM_DESTROY:
            rc = handle_stream_destroy(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_STREAM_SYNCHRONIZE:
            rc = handle_stream_synchronize(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_STREAM_WAIT_EVENT:
            rc = handle_stream_wait_event(ctx, buf, hdr.payload_len);
            break;

        /* Forwarded stubs */
        case GPU_CMD_GET_LAST_ERROR:
            rc = handle_get_last_error(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_CTX_SYNCHRONIZE:
            rc = handle_ctx_synchronize(fd);
            break;
        case GPU_CMD_DEVICE_RESET:
            rc = handle_device_reset(fd);
            break;
        case GPU_CMD_SET_DEVICE_FLAGS:
            rc = handle_set_device_flags(fd, buf, hdr.payload_len);
            break;
        case GPU_CMD_CACHE_CONFIG:
            rc = handle_cache_config(fd, buf, hdr.payload_len);
            break;

        /* Event operations */
        case GPU_CMD_EVENT_CREATE:
            rc = handle_event_create(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_EVENT_DESTROY:
            rc = handle_event_destroy(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_EVENT_RECORD:
            rc = handle_event_record(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_EVENT_SYNCHRONIZE:
            rc = handle_event_synchronize(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_EVENT_ELAPSED_TIME:
            rc = handle_event_elapsed_time(ctx, buf, hdr.payload_len);
            break;

        /* Resource management */
        case GPU_CMD_SET_MEMORY_QUOTA:
            rc = handle_set_memory_quota(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_GET_USAGE_STATS:
            rc = handle_get_usage_stats(ctx);
            break;

        /* CUDA Driver API (Phase 2 — Ollama / ML frameworks) */
        case GPU_CMD_GET_DRIVER_RELEASE:
            rc = handle_get_driver_release(fd);
            break;
        case GPU_CMD_GET_DRIVER_VERSION:
            rc = handle_get_driver_version(fd);
            break;
        case GPU_CMD_GET_DEVICE_UUID:
            rc = handle_get_device_uuid(fd, buf, hdr.payload_len);
            break;
        case GPU_CMD_CTX_CREATE:
            rc = handle_ctx_create(fd, buf, hdr.payload_len);
            break;
        case GPU_CMD_MEM_GET_INFO:
            rc = handle_mem_get_info(ctx);
            break;
        case GPU_CMD_CTX_DESTROY:
            rc = handle_ctx_destroy(fd);
            break;

        /* cuBLAS GEMM proxy */
        case GPU_CMD_CUBLAS_GEMM_BATCHED:
            rc = handle_cublas_gemm_batched(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_CUBLAS_GEMM_STRIDED:
            rc = handle_cublas_gemm_strided(ctx, buf, hdr.payload_len);
            break;
        case GPU_CMD_CUBLAS_LT_MATMUL:
            rc = handle_cublas_lt_matmul(ctx, buf, hdr.payload_len);
            break;

        case GPU_CMD_GOODBYE:
            LOG_INFO("CID %u: graceful disconnect (mem=%lu kernels=%u ktime=%lu µs)",
                     cid,
                     (unsigned long)ctx->memory_allocated,
                     ctx->kernel_launches,
                     (unsigned long)ctx->kernel_time_us);
            send_response(fd, GPU_CMD_GOODBYE, 0, NULL, 0);
            goto done;
        default:
            LOG_ERR("CID %u: unknown command 0x%02x", cid, hdr.cmd);
            send_response(fd, hdr.cmd, -1, NULL, 0);
            break;
        }

        if (rc < 0) {
            LOG_ERR("CID %u: handler error, disconnecting", cid);
            break;
        }
    }

done:
    free(buf);
    steps_wait(ctx);
    cleanup_connection(ctx);
    quota_slot_release();          /* drop this connection from the VM total */
    close(fd);
    LOG_INFO("VM CID %u disconnected (resources cleaned up)", cid);
    free(ctx);
    return NULL;
}

/* ================================================================
 * Signal handlers
 * ================================================================ */

static void sig_handler(int sig)
{
    (void)sig;
    g_running = 0;
    /* Take forked workers down with the supervisor so a restart can't orphan
     * them (orphaned workers keep their CUDA contexts → VRAM leak across
     * restarts). Only the supervisor reaches here with children to signal;
     * workers reset SIGTERM to SIG_DFL and exit before re-entering this path.
     * Guard so a worker that somehow runs this can't signal the group. */
    if (!g_in_forked_worker) {
        signal(SIGTERM, SIG_IGN);   /* don't re-signal ourselves in the group */
        kill(0, SIGTERM);           /* SIGTERM to our process group → workers */

        /* Deterministic supervisor exit. On WSL2 the supervisor parks in a
         * sleep() loop while tcp_listener_thread blocks in accept(); without
         * closing the listen FDs that thread never returns and the supervisor
         * can orphan to init on a fast `systemctl restart`. The supervisor
         * holds NO CUDA context (CUDA-free by SEC-1 design), so there is
         * nothing to clean up — shut the listeners and exit immediately.
         * async-signal-safe: shutdown/close/_exit are all on the safe list. */
        if (g_vsock_listen_fd >= 0) { shutdown(g_vsock_listen_fd, SHUT_RDWR); close(g_vsock_listen_fd); }
        if (g_tcp_listen_fd   >= 0) { shutdown(g_tcp_listen_fd,   SHUT_RDWR); close(g_tcp_listen_fd);   }
        _exit(0);
    }
}

/* SIGHUP: set flag for main loop to reload tokens (async-signal-safe) */
static void sighup_handler(int sig)
{
    (void)sig;
    g_reload_tokens = 1;
}

/* ================================================================
 * SEC-1: GPU probe, child reaper, per-connection dispatch
 * ================================================================ */

/* Probe GPU in a short-lived child so the supervisor never initializes CUDA
 * in its own address space (CUDA state cannot survive fork()). Returns the
 * device count (0 = none/unavailable). */
static int probe_gpu_available(void)
{
    pid_t pid = fork();
    if (pid < 0) {
        LOG_ERR("GPU probe fork failed: %s", strerror(errno));
        return 0;
    }
    if (pid == 0) {
        if (cuInit(0) != CUDA_SUCCESS) _exit(0);
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) _exit(0);
        /* Say at the start what would make every customer's work fail later. */
        if (n > 0) card_stays_out_of_our_memory();
        if (n > 0 && !resolve_cuFuncGetParamInfo())
            LOG_ERR("This card can't be shared: the NVIDIA driver is too old (CUDA 12 or newer is needed).");
        _exit(n > 255 ? 255 : n);   /* exit code carries device count */
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return 0;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 0;
}

/* Reap forked workers. MUST be installed AFTER probe_gpu_available() —
 * an auto-reaping disposition would make the probe's waitpid() fail ECHILD. */
static void sigchld_handler(int sig)
{
    (void)sig;
    int saved = errno;
    while (waitpid(-1, NULL, WNOHANG) > 0) { /* drain */ }
    errno = saved;
}

/* Threaded vs forked handoff. Takes ownership of ctx and ctx->fd. */
static void dispatch_connection(ConnectionCtx *ctx)
{
    if (g_isolation_mode == ISOLATION_THREADED) {
        pthread_t tid;
        if (pthread_create(&tid, NULL, connection_handler, ctx) != 0) {
            LOG_ERR("pthread_create failed: %s", strerror(errno));
            close(ctx->fd);
            free(ctx);
            return;
        }
        pthread_detach(tid);
        return;
    }

    /* AUTO or FORK -> isolate this connection in its own process. */
    fflush(NULL);                 /* flush stdio so buffers aren't duplicated */
    /* The other listener may be reloading the tokens. The worker must not inherit
     * a half-read list, nor a lock that nobody in it will ever release. */
    pthread_mutex_lock(&g_token_lock);
    pid_t pid = fork();
    pthread_mutex_unlock(&g_token_lock);
    if (pid < 0) {
        /* Refuse rather than silently fall back to a shared context: the
         * supervisor holds no CUDA context to fall back to, and under-isolating
         * would reopen SEC-1. */
        LOG_ERR("worker fork failed: %s — refusing connection (no under-isolation)",
                strerror(errno));
        close(ctx->fd);
        free(ctx);
        return;
    }
    if (pid == 0) {
        /* CHILD */
        if (g_vsock_listen_fd >= 0) close(g_vsock_listen_fd);
        if (g_tcp_listen_fd   >= 0) close(g_tcp_listen_fd);
        signal(SIGCHLD, SIG_DFL);   /* child has no workers of its own */
        /* Reset SIGTERM to default: the inherited supervisor handler only sets
         * g_running, which a worker blocked in read_exact() never re-checks —
         * so SIGTERM would be ignored and the worker would orphan on daemon
         * shutdown, surviving with its GPU context held. Default disposition
         * terminates the worker immediately; its kernel cleanup releases the
         * CUDA context. Per-connection cleanup is idempotent at the OS level. */
        signal(SIGTERM, SIG_DFL);
        g_in_forked_worker = 1;

        CUresult cr = cuInit(0);
        if (cr != CUDA_SUCCESS) {
            LOG_ERR("worker cuInit failed (%d)", cr);
            close(ctx->fd);
            _exit(GPU_EX_CUINIT);
        }
        connection_handler(ctx);    /* runs loop, cleans up, closes fd, frees ctx */
        _exit(GPU_EX_OK);
    }

    /* PARENT: child owns the connection now. */
    close(ctx->fd);
    free(ctx);
}

/* Check and reload tokens if signaled. Call from the accept loops after accept()
 * too: a signal doesn't end a waiting accept(), and the next connection is often
 * the very VM whose token was just added. */
static void maybe_reload_tokens(void)
{
    if (g_reload_tokens) load_tokens();
}

static void usage(const char *prog)
{
    fprintf(stderr, "Usage: %s [-p port] [-t timeout_sec] [-T tcp_bind] [-v]\n", prog);
    fprintf(stderr, "  -p port          vsock/TCP port (default: %d)\n", GPU_PROXY_PORT);
    fprintf(stderr, "  -t timeout_sec   kernel timeout (default: %d, 0=disable)\n",
            (int)(GPU_DEFAULT_KERNEL_TIMEOUT_US / 1000000));
    fprintf(stderr, "  -T tcp_bind      enable TCP listener on addr (e.g. %s)\n", GPU_PROXY_TCP_BIND);
    fprintf(stderr, "  -v               verbose logging\n");
    fprintf(stderr, "  -i mode          isolation: auto (default) | threaded | fork\n");
    fprintf(stderr, "                   auto/fork = one worker process per VM (SEC-1)\n");
    fprintf(stderr, "                   threaded  = shared context, NO isolation\n");
    fprintf(stderr, "  -w               alias for -i fork\n");
    exit(1);
}

/* ================================================================
 * TCP listener thread — runs alongside vsock listener in main()
 * ================================================================ */
static void *tcp_listener_thread(void *arg)
{
    int port = *(int *)arg;

    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        LOG_ERR("TCP socket() failed: %s", strerror(errno));
        return NULL;
    }
    g_tcp_listen_fd = listen_fd;

    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr = {
        .sin_family = AF_INET,
        .sin_port   = htons((uint16_t)port),
    };
    inet_aton(g_tcp_bind, &addr.sin_addr);

    if (bind(listen_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        LOG_ERR("TCP bind(%s:%d) failed: %s", g_tcp_bind, port, strerror(errno));
        close(listen_fd);
        return NULL;
    }

    if (listen(listen_fd, 16) < 0) {
        LOG_ERR("TCP listen() failed: %s", strerror(errno));
        close(listen_fd);
        return NULL;
    }

    LOG_INFO("TCP listener on %s:%d (auth-token required)", g_tcp_bind, port);

    while (g_running) {
        maybe_reload_tokens();

        struct sockaddr_in peer;
        socklen_t peer_len = sizeof(peer);
        int client_fd = accept(listen_fd, (struct sockaddr *)&peer, &peer_len);
        if (client_fd < 0) {
            if (errno == EINTR) continue;
            LOG_ERR("TCP accept() failed: %s", strerror(errno));
            break;
        }

        /* Disable Nagle — critical for low-latency RPC */
        int nodelay = 1;
        setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        int quickack = 1;
        setsockopt(client_fd, IPPROTO_TCP, TCP_QUICKACK, &quickack, sizeof(quickack));

        /* Keepalive: detect a dead/half-open peer (killed VM runner, dropped
         * link) so the worker's blocking read_exact() returns error and the
         * connection_handler loop breaks → cleanup_connection → _exit. Without
         * this a worker blocks forever holding its CUDA context (VRAM leak).
         * ~90s to detection: 60s idle + 3 probes × 10s. */
        int ka = 1;
        setsockopt(client_fd, SOL_SOCKET,  SO_KEEPALIVE,  &ka, sizeof(ka));
        int ka_idle = 60, ka_intvl = 10, ka_cnt = 3;
        setsockopt(client_fd, IPPROTO_TCP, TCP_KEEPIDLE,  &ka_idle,  sizeof(ka_idle));
        setsockopt(client_fd, IPPROTO_TCP, TCP_KEEPINTVL, &ka_intvl, sizeof(ka_intvl));
        setsockopt(client_fd, IPPROTO_TCP, TCP_KEEPCNT,   &ka_cnt,   sizeof(ka_cnt));

        ConnectionCtx *ctx = calloc(1, sizeof(ConnectionCtx));
        if (!ctx) {
            LOG_ERR("calloc failed for connection context");
            close(client_fd);
            continue;
        }
        ctx->fd = client_fd;
        ctx->peer_cid = 0;  /* No CID for TCP — identified by token */
        ctx->is_tcp = 1;

        maybe_reload_tokens();
        dispatch_connection(ctx);
    }

    close(listen_fd);
    return NULL;
}

/* ================================================================
 * Main
 * ================================================================ */

int main(int argc, char **argv)
{
    int port = GPU_PROXY_PORT;
    int opt;

    while ((opt = getopt(argc, argv, "p:t:T:vi:w")) != -1) {
        switch (opt) {
        case 'p': port = atoi(optarg); break;
        case 't': g_kernel_timeout_us = (uint64_t)atoi(optarg) * 1000000ULL; break;
        case 'T': g_tcp_enabled = 1; g_tcp_bind = optarg; break;
        case 'v': g_verbose = 1; break;
        case 'i':
            if      (!strcmp(optarg, "auto"))     g_isolation_mode = ISOLATION_AUTO;
            else if (!strcmp(optarg, "threaded")) g_isolation_mode = ISOLATION_THREADED;
            else if (!strcmp(optarg, "fork"))     g_isolation_mode = ISOLATION_FORK;
            else { fprintf(stderr, "invalid -i mode '%s'\n", optarg); usage(argv[0]); }
            break;
        case 'w': g_isolation_mode = ISOLATION_FORK; break;   /* Phase 2 alias */
        default: usage(argv[0]);
        }
    }

    /* Also enable verbose via environment variable (useful when launched by NodeAgent) */
    if (!g_verbose && getenv("GPU_PROXY_VERBOSE"))
        g_verbose = 1;

    /* SEC-1: isolation mode env override (NodeAgent / scheduler, Phases 2-3) */
    {
        const char *iso = getenv("DECLOUD_GPU_ISOLATION");
        if (iso) {
            if      (!strcmp(iso, "auto"))     g_isolation_mode = ISOLATION_AUTO;
            else if (!strcmp(iso, "threaded")) g_isolation_mode = ISOLATION_THREADED;
            else if (!strcmp(iso, "fork"))     g_isolation_mode = ISOLATION_FORK;
        }
    }

    signal(SIGINT, sig_handler);
    signal(SIGTERM, sig_handler);
    signal(SIGPIPE, SIG_IGN);
    signal(SIGHUP, sighup_handler);

    /* Per-tenant VRAM quota ledger — MUST be created before any worker fork so
     * all workers share the same mapping. */
    quota_ledger_init();

    /* Load auth tokens for TCP connections */
    load_tokens();

    /* CUDA availability.
     * Threaded mode runs handlers in THIS process, so it must init CUDA here.
     * Auto/fork keep the supervisor CUDA-free (CUDA state cannot survive fork);
     * each worker inits its own context and a forked probe reports the count. */
    if (g_isolation_mode == ISOLATION_THREADED) {
        CUresult cr = cuInit(0);
        if (cr != CUDA_SUCCESS) {
            LOG_ERR("cuInit failed (%d) — is the NVIDIA driver loaded?", cr);
            return 1;
        }
        int dev_count = 0;
        cudaError_t cerr = cudaGetDeviceCount(&dev_count);
        if (cerr != cudaSuccess || dev_count == 0) {
            LOG_ERR("No CUDA devices found (cudaGetDeviceCount=%d, err=%s)",
                    dev_count, cudaGetErrorString(cerr));
            return 1;
        }
        g_gpu_available = dev_count;
        LOG_INFO("Found %d CUDA device(s) [threaded — shared context, NO tenant isolation]",
                 dev_count);
        for (int i = 0; i < dev_count; i++) {
            struct cudaDeviceProp props;
            cudaGetDeviceProperties(&props, i);
            LOG_INFO("  GPU %d: %s (%ldMB, compute %d.%d)",
                     i, props.name,
                     (long)(props.totalGlobalMem / (1024 * 1024)),
                     props.major, props.minor);
        }
    } else {
        g_gpu_available = probe_gpu_available();
        if (g_gpu_available == 0) {
            LOG_ERR("No CUDA devices (probe) — nothing to proxy, exiting");
            return 1;
        }
        LOG_INFO("Found %d CUDA device(s) [probe] — supervisor CUDA-free; "
                 "per-VM fork isolation active (SEC-1)", g_gpu_available);
    }

    /* Child reaper — install AFTER the probe (auto-reap would break its waitpid). */
    signal(SIGCHLD, sigchld_handler);

    /* Create vsock listener (may fail on WSL2 — fall through to TCP-only) */
    int listen_fd = socket(AF_VSOCK, SOCK_STREAM, 0);
    g_vsock_listen_fd = listen_fd;
    if (listen_fd < 0) {
        if (g_tcp_enabled) {
            LOG_INFO("vsock unavailable (%s) — running TCP-only mode", strerror(errno));

            /* Start TCP listener in foreground */
            pthread_t tcp_tid;
            if (pthread_create(&tcp_tid, NULL, tcp_listener_thread, &port) != 0) {
                LOG_ERR("Failed to start TCP listener: %s", strerror(errno));
                return 1;
            }

            /* Wait for shutdown signal */
            while (g_running) {
                maybe_reload_tokens();
                sleep(1);
            }
            LOG_INFO("Shutting down (TCP-only mode)");
            return 0;
        }
        LOG_ERR("socket(AF_VSOCK) failed: %s", strerror(errno));
        return 1;
    }

    struct sockaddr_vm addr = {
        .svm_family = AF_VSOCK,
        .svm_cid    = VMADDR_CID_ANY,  /* Accept from any VM */
        .svm_port   = (unsigned int)port,
    };

    if (bind(listen_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        LOG_ERR("bind(vsock port %d) failed: %s", port, strerror(errno));
        close(listen_fd);

        /* vsock bind failed but TCP is available — fall through to TCP-only */
        if (g_tcp_enabled) {
            LOG_INFO("vsock bind failed — falling back to TCP-only mode");
            pthread_t tcp_tid;
            if (pthread_create(&tcp_tid, NULL, tcp_listener_thread, &port) != 0) {
                LOG_ERR("Failed to start TCP listener: %s", strerror(errno));
                return 1;
            }
            while (g_running) {
                maybe_reload_tokens();
                sleep(1);
            }
            LOG_INFO("Shutting down (TCP-only mode)");
            return 0;
        }
        return 1;
    }

    if (listen(listen_fd, 16) < 0) {
        LOG_ERR("listen() failed: %s", strerror(errno));
        close(listen_fd);
        return 1;
    }

    LOG_INFO("Listening on vsock port %d (CID=any) — kernel launch enabled, "
             "timeout=%lu s, quotas=enabled",
             port, (unsigned long)(g_kernel_timeout_us / 1000000));

    /* Start TCP listener thread if enabled */
    pthread_t tcp_tid = 0;
    if (g_tcp_enabled) {
        if (pthread_create(&tcp_tid, NULL, tcp_listener_thread, &port) != 0) {
            LOG_ERR("Failed to start TCP listener thread: %s", strerror(errno));
        }
    }

    /* Accept loop (vsock) */
    while (g_running) {
        maybe_reload_tokens();

        struct sockaddr_vm peer;
        socklen_t peer_len = sizeof(peer);
        int client_fd = accept(listen_fd, (struct sockaddr *)&peer, &peer_len);
        if (client_fd < 0) {
            if (errno == EINTR) continue;
            LOG_ERR("accept() failed: %s", strerror(errno));
            break;
        }

        /* vsock has no keepalive — bound a half-open worker's blocking read
         * with an idle ceiling so it can't leak its CUDA context forever. */
        struct timeval rcv_to = { .tv_sec = 600, .tv_usec = 0 };  /* 10 min */
        setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));

        ConnectionCtx *ctx = calloc(1, sizeof(ConnectionCtx));
        if (!ctx) {
            LOG_ERR("calloc failed for connection context");
            close(client_fd);
            continue;
        }
        ctx->fd = client_fd;
        ctx->peer_cid = peer.svm_cid;
        ctx->is_tcp = 0;

        maybe_reload_tokens();
        dispatch_connection(ctx);
    }

    LOG_INFO("Shutting down");
    close(listen_fd);
    return 0;
}