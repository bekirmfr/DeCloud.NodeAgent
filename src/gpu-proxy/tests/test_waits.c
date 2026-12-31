/*
 * Which questions does the guest library really send to the host? A stand-in host at the other end
 * of a socket notes them. No graphics card needed.
 */
#include "../shim/cuda_shim.c"

static uint8_t g_asked[64];
static volatile int g_asked_count = 0;
static volatile int g_next_status = 0;

static void *host(void *arg)
{
    int fd = *(int *)arg;
    GpuProxyHeader hdr;
    static char payload[4096];
    while (read_exact(fd, &hdr, sizeof(hdr)) == 0) {
        if (hdr.payload_len && read_exact(fd, payload, hdr.payload_len) < 0) break;
        if (hdr.flags & GPU_FLAG_NO_ANSWER) continue;
        g_asked[g_asked_count++] = hdr.cmd;

        GpuOccupancyMaxBlocksResponse blocks = { .numBlocks = 8 };
        GpuProxyHeader answer = { .magic = GPU_PROXY_MAGIC, .version = GPU_PROXY_VERSION, .cmd = hdr.cmd, .status = g_next_status };
        g_next_status = 0;
        const void *content = NULL;
        if (hdr.cmd == GPU_CMD_OCCUPANCY_MAX_BLOCKS) { content = &blocks; answer.payload_len = sizeof(blocks); }
        if (hdr.cmd == GPU_CMD_MEMCPY && ((GpuMemcpyRequest *)payload)->kind == GPU_MEMCPY_DEVICE_TO_HOST) {
            content = payload; answer.payload_len = (uint32_t)((GpuMemcpyRequest *)payload)->count;
        }
        send_message(fd, &answer, content, answer.payload_len);
    }
    return NULL;
}

static int g_failed = 0;
static void expect(const char *what, int asked)
{
    int ok = g_asked_count == asked;
    printf("  %s: %s\n", ok ? "ok" : "FAILED", what);
    if (!ok) { printf("    asked %d times, expected %d\n", g_asked_count, asked); g_failed = 1; }
    g_asked_count = 0;
}
static void step(void) { char s[16] = {0}; rpc_launch(s, sizeof(s)); }

int main(void)
{
    int pair[2];
    pthread_t t;
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair)) return 1;
    pthread_create(&t, NULL, host, &pair[1]);
    g_conn_fd = pair[0];
    g_initialized = 1;
    g_host_version = 3;

    void *card = (void *)0x1000;
    char here[16] = {0};

    cudaStreamSynchronize(NULL);
    expect("the first wait is sent", 1);
    cudaStreamSynchronize(NULL); cudaDeviceSynchronize();
    expect("a wait with nothing to wait for is not", 0);
    step(); cudaStreamSynchronize(NULL); cudaStreamSynchronize(NULL);
    expect("after a step one wait is sent", 1);
    step(); cudaMemcpy(here, card, sizeof(here), cudaMemcpyDeviceToHost); cudaStreamSynchronize(NULL);
    expect("a copy from the card has waited already", 1);
    step(); cudaMemcpy(card, here, sizeof(here), cudaMemcpyHostToDevice); cudaStreamSynchronize(NULL);
    expect("a copy to the card has not", 2);
    cudaMemset(card, 0, 16); cudaStreamSynchronize(NULL);
    expect("a fill of card memory is work", 2);

    step(); g_next_status = 702;
    int first = cudaStreamSynchronize(NULL);
    cudaStreamSynchronize(NULL);
    expect("after an error the next wait asks again", 2);
    if (first != 702) { printf("  FAILED: the error is passed on\n"); g_failed = 1; }

    static char f, g;
    char name[] = "f";
    __cudaRegisterFunction(NULL, &f, name, name, 0, 0, 0, 0, 0, 0);
    __cudaRegisterFunction(NULL, &g, name, name, 0, 0, 0, 0, 0, 0);
    find_registered_function((uint64_t)(uintptr_t)&f)->registered = 1;
    find_registered_function((uint64_t)(uintptr_t)&g)->registered = 1;
    int blocks = 0;
    for (int i = 0; i < 3; i++) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, &f, 128, 0);
    expect("the size question is sent once", 1);
    if (blocks != 8) { printf("  FAILED: the answer is remembered\n"); g_failed = 1; }
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, &f, 256, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, &g, 128, 0);
    expect("and again for another size or function", 2);

    fflush(stdout);
    _exit(g_failed);
}
