// GPU lab, small checks. Every check knows the right answer, so a direct run on the card
// must pass them all; a check that then fails through GPU sharing shows a sharing bug.
//   checks list        names the groups
//   checks GROUP       runs one, so that an error in one group can't hide the others
// Prints one line per check: "PASS name", "FAIL name: why" or "TIME name value unit".
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>

typedef unsigned int u32;
static int failures = 0;

static void must(cudaError_t e, const char *what) {
    if (e == cudaSuccess) return;
    printf("FAIL %s: card error %d (%s)\n", what, (int)e, cudaGetErrorString(e));
    fflush(stdout);
    exit(2);
}
#define OK(call) must((call), #call)

static void report(const char *name, size_t bad, size_t total) {
    if (bad) { failures++; printf("FAIL %s: %zu of %zu values wrong\n", name, bad, total); }
    else printf("PASS %s\n", name);
    fflush(stdout);
}
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

__host__ __device__ static u32 mix(u32 x, int rounds) {
    for (int i = 0; i < rounds; i++) x = x * 1664525u + 1013904223u;
    return x;
}
// Slow on purpose: the result is ready only after all rounds.
__global__ void slow_fill(u32 *out, int n, u32 seed, int rounds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mix(i + seed, rounds);
}
__global__ void slow_copy(u32 *out, const u32 *in, int n, int rounds, u32 zero) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // zero is always 0, but the compiler can't know that and drop the waiting.
    if (i < n) { u32 wait = mix(i, rounds); out[i] = in[i] + (wait & zero); }
}
__global__ void tiny(u32 *out) { if (threadIdx.x == 0) out[0] += 1; }

struct Shape { long long a; int b; char c; double d; short e[3]; };
__global__ void many_params(double *out, char c, short s, int i, long long l, float f, double d,
                            Shape sh, bool flag, const u32 *in, unsigned char uc) {
    double v[] = {(double)c, (double)s, (double)i, (double)l, f, d, (double)sh.a, (double)sh.b,
                  (double)sh.c, sh.d, (double)sh.e[2], flag ? 1.0 : 0.0, (double)in[3], (double)uc};
    if (threadIdx.x < 14) out[threadIdx.x] = v[threadIdx.x];
}
// Whole numbers, so there is no rounding: every card gives the same answer.
__global__ void matmul(const signed char *a, const signed char *b, int *out, int rows, int inner, int cols) {
    int r = blockIdx.y * blockDim.y + threadIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    int s = 0;
    for (int k = 0; k < inner; k++) s += a[(size_t)r * inner + k] * b[(size_t)c * inner + k];
    out[(size_t)r * cols + c] = s;
}

static const int N = 1 << 20;              // values in the ordering checks
static int blocks(int n) { return (n + 255) / 256; }

static void copies() {
    for (size_t size : {(size_t)1, (size_t)4097, ((size_t)32 << 20) + 13, (size_t)200 << 20}) {
        std::vector<unsigned char> in(size), out(size);
        for (size_t i = 0; i < size; i++) in[i] = (unsigned char)(i * 31 + (i >> 9));
        void *a, *b;
        OK(cudaMalloc(&a, size)); OK(cudaMalloc(&b, size));
        OK(cudaMemcpy(a, in.data(), size, cudaMemcpyHostToDevice));
        OK(cudaMemcpy(b, a, size, cudaMemcpyDeviceToDevice));
        OK(cudaMemcpy(out.data(), b, size, cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (size_t i = 0; i < size; i++) bad += in[i] != out[i];
        char name[64]; snprintf(name, sizeof name, "copy of %zu bytes", size);
        report(name, bad, size);
        OK(cudaFree(a)); OK(cudaFree(b));
    }
}

// Rows with unused space between them, as frameworks store parts of a table: to the card, to
// another place on it with other gaps, and back. The unused space must stay as it was.
static void padded_copy(const char *name, size_t rows, size_t width) {
    const size_t gap1 = width + 156, gap2 = width + 28, gap3 = width + 7;
    std::vector<unsigned char> in(rows * gap1), out(rows * gap3, 0xEE), mid(rows * gap2);
    for (size_t i = 0; i < in.size(); i++) in[i] = (unsigned char)(i % 251);
    unsigned char *d, *e;
    OK(cudaMalloc(&d, rows * gap2)); OK(cudaMalloc(&e, rows * gap1));
    OK(cudaMemset(d, 0xEE, rows * gap2)); OK(cudaMemset(e, 0xEE, rows * gap1));
    OK(cudaDeviceSynchronize());  // clearing goes on after the call returns, and the copies use another stream
    cudaStream_t s; OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    OK(cudaMemcpy2DAsync(d, gap2, in.data(), gap1, width, rows, cudaMemcpyHostToDevice, s));
    OK(cudaMemcpy2DAsync(e, gap1, d, gap2, width, rows, cudaMemcpyDeviceToDevice, s));
    OK(cudaMemcpy2DAsync(out.data(), gap3, e, gap1, width, rows, cudaMemcpyDeviceToHost, s));
    OK(cudaStreamSynchronize(s));
    OK(cudaMemcpy(mid.data(), d, mid.size(), cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < gap3; c++) bad += out[r * gap3 + c] != (c < width ? in[r * gap1 + c] : 0xEE);
        for (size_t c = 0; c < gap2; c++) bad += mid[r * gap2 + c] != (c < width ? in[r * gap1 + c] : 0xEE);
    }
    report(name, bad, rows * (gap2 + gap3));
    OK(cudaStreamDestroy(s)); OK(cudaFree(d)); OK(cudaFree(e));
}
static void padded_copies() {
    padded_copy("copy of rows with gaps", 64, 100);
    padded_copy("copy of many rows with gaps", 90000, 1000);     // more than one message
    padded_copy("copy of long rows with gaps", 2, (33 << 20) + 5);
}

static size_t wrong(const u32 *dev, u32 seed, int rounds) {
    std::vector<u32> h(N);
    OK(cudaMemcpy(h.data(), dev, N * 4, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (int i = 0; i < N; i++) bad += h[i] != mix(i + seed, rounds);
    return bad;
}

static void clearing() {
    u32 *a, h[1000]; std::vector<u32> all(N);
    OK(cudaMalloc(&a, N * 4));
    OK(cudaMemset(a, 0x5A, N * 4));
    OK(cudaMemcpy(all.data(), a, N * 4, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (u32 v : all) bad += v != 0x5A5A5A5Au;
    report("clearing memory before any step", bad, N);
    tiny<<<1, 32>>>(a); OK(cudaGetLastError());
    OK(cudaMemset(a, 0, N * 4));
    OK(cudaMemcpy(h, a, sizeof h, cudaMemcpyDeviceToHost));
    bad = 0;
    for (u32 v : h) bad += v != 0;
    report("clearing memory after a step", bad, 1000);
    OK(cudaFree(a));
}

// Work on one stream must happen in the order it was asked for. Bug 23a suspect.
// The expected values cost host time too, so they use few rounds; slow_copy does the waiting.
static const int rounds = 20000, repeats = 5, few = 200;

static void order_copy() {
    u32 *a, *b, *c;
    OK(cudaMalloc(&a, N * 4)); OK(cudaMalloc(&b, N * 4)); OK(cudaMalloc(&c, N * 4));
    cudaStream_t s; OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    size_t bad = 0;
    for (u32 k = 1; k <= repeats; k++) {
        slow_fill<<<blocks(N), 256, 0, s>>>(a, N, k * 7919, few); OK(cudaGetLastError());
        OK(cudaMemsetAsync(b, 0, N * 4, s)); OK(cudaMemsetAsync(c, 0, N * 4, s));
        OK(cudaStreamSynchronize(s));
        slow_copy<<<blocks(N), 256, 0, s>>>(c, a, N, rounds, 0); OK(cudaGetLastError());
        OK(cudaMemcpyAsync(b, c, N * 4, cudaMemcpyDeviceToDevice, s));
        OK(cudaStreamSynchronize(s));
        bad += wrong(b, k * 7919, few);
    }
    report("copy on the card waits for the step before it", bad, (size_t)N * repeats);
    OK(cudaStreamDestroy(s)); OK(cudaFree(a)); OK(cudaFree(b)); OK(cudaFree(c));
}

static void order_input() {
    u32 *a, *b, *c;
    OK(cudaMalloc(&a, N * 4)); OK(cudaMalloc(&b, N * 4)); OK(cudaMalloc(&c, N * 4));
    cudaStream_t s; OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    size_t bad = 0;
    std::vector<u32> junk(N, 0xDEADBEEF);
    for (u32 k = 1; k <= repeats; k++) {
        slow_fill<<<blocks(N), 256, 0, s>>>(a, N, k * 104729, few); OK(cudaGetLastError());
        slow_copy<<<blocks(N), 256, 0, s>>>(b, a, N, rounds, 0); OK(cudaGetLastError());
        OK(cudaMemcpyAsync(a, junk.data(), N * 4, cudaMemcpyHostToDevice, s));
        OK(cudaStreamSynchronize(s));
        bad += wrong(b, k * 104729, few);
    }
    report("new input waits for the step before it", bad, (size_t)N * repeats);
    OK(cudaStreamDestroy(s)); OK(cudaFree(a)); OK(cudaFree(b)); OK(cudaFree(c));
}

static void order_clear() {
    u32 *a, *b, *c;
    OK(cudaMalloc(&a, N * 4)); OK(cudaMalloc(&b, N * 4)); OK(cudaMalloc(&c, N * 4));
    cudaStream_t s; OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    size_t bad = 0;
    for (u32 k = 1; k <= repeats; k++) {
        slow_fill<<<blocks(N), 256, 0, s>>>(a, N, k * 1299709, few); OK(cudaGetLastError());
        slow_copy<<<blocks(N), 256, 0, s>>>(b, a, N, rounds, 0); OK(cudaGetLastError());
        OK(cudaMemsetAsync(a, 0, N * 4, s));
        OK(cudaStreamSynchronize(s));
        bad += wrong(b, k * 1299709, few);
    }
    report("clearing memory waits for the step before it", bad, (size_t)N * repeats);
    OK(cudaStreamDestroy(s)); OK(cudaFree(a)); OK(cudaFree(b)); OK(cudaFree(c));
}

static void order_streams() {
    u32 *a, *b, *c;
    OK(cudaMalloc(&a, N * 4)); OK(cudaMalloc(&b, N * 4)); OK(cudaMalloc(&c, N * 4));
    cudaStream_t s; OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    size_t bad = 0;
    cudaStream_t t; OK(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking));
    cudaEvent_t e; OK(cudaEventCreate(&e));
    for (u32 k = 1; k <= repeats; k++) {
        slow_fill<<<blocks(N), 256, 0, s>>>(a, N, k * 15485863, few); OK(cudaGetLastError());
        OK(cudaMemsetAsync(b, 0, N * 4, s));
        slow_copy<<<blocks(N), 256, 0, s>>>(b, a, N, rounds, 0); OK(cudaGetLastError());
        OK(cudaEventRecord(e, s));
        OK(cudaStreamWaitEvent(t, e, 0));
        slow_copy<<<blocks(N), 256, 0, t>>>(c, b, N, 1, 0); OK(cudaGetLastError());
        OK(cudaStreamSynchronize(t));
        bad += wrong(c, k * 15485863, few);
    }
    report("a second stream waits for the first", bad, (size_t)N * repeats);
    OK(cudaEventDestroy(e)); OK(cudaStreamDestroy(t));
    OK(cudaStreamDestroy(s)); OK(cudaFree(a)); OK(cudaFree(b)); OK(cudaFree(c));
}

static void params() {
    double *d, h[14]; u32 *in, hin[4] = {1, 2, 3, 77};
    OK(cudaMalloc(&d, sizeof h)); OK(cudaMalloc(&in, sizeof hin));
    OK(cudaMemcpy(in, hin, sizeof hin, cudaMemcpyHostToDevice));
    Shape sh = {1LL << 40, -5, 'x', 2.5, {7, 8, 9}};
    many_params<<<1, 32>>>(d, (char)-3, (short)-300, 70000, -(1LL << 50), 0.5f, 1e-9, sh, true, in, (unsigned char)200);
    OK(cudaDeviceSynchronize());
    OK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
    double want[14] = {-3, -300, 70000, -(double)(1LL << 50), 0.5, 1e-9, (double)(1LL << 40), -5, 'x', 2.5, 9, 1, 77, 200};
    size_t bad = 0;
    for (int i = 0; i < 14; i++) bad += h[i] != want[i];
    report("mixed parameters reach the card", bad, 14);
    OK(cudaFree(d)); OK(cudaFree(in));
}

// Apps ask for the last error after a step. One that can't start must not look fine.
// A host may tell about this one only when the program waits. It must tell, and once.
static void late_error() {
    u32 *d; OK(cudaMalloc(&d, 4)); OK(cudaMemset(d, 0, 4));
    tiny<<<1, 1, 100 << 20>>>(d);               // more shared memory than any card has
    int told = (cudaGetLastError() != cudaSuccess) + (cudaDeviceSynchronize() != cudaSuccess);
    cudaGetLastError();
    int again = cudaDeviceSynchronize() != cudaSuccess;
    tiny<<<1, 1>>>(d);
    u32 h = 0; OK(cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost));
    report("an error on the way is told once, and work goes on", (told != 1) + again + (h != 1), 3);
}
static void launch_error() {
    u32 *d; OK(cudaMalloc(&d, 4)); OK(cudaMemset(d, 0, 4));
    tiny<<<1, 100000>>>(d);                     // more threads than any card allows
    cudaError_t peek = cudaPeekAtLastError(), get = cudaGetLastError(), after = cudaGetLastError();
    report("a step that can't start is reported once", (peek == cudaSuccess) + (get == cudaSuccess) + (after != cudaSuccess), 3);
}

// The table sizes of a 3B and an 8B model.
static void multiply(const char *name, int inner, int cols) {
    const int rows = 64;
    std::vector<signed char> a((size_t)rows * inner), b((size_t)cols * inner);
    for (size_t i = 0; i < a.size(); i++) a[i] = (signed char)(mix((u32)i, 3) >> 24);
    for (size_t i = 0; i < b.size(); i++) b[i] = (signed char)(mix((u32)i + 9, 3) >> 24);
    signed char *da, *db; int *dout;
    OK(cudaMalloc(&da, a.size())); OK(cudaMalloc(&db, b.size())); OK(cudaMalloc(&dout, (size_t)rows * cols * 4));
    OK(cudaMemcpy(da, a.data(), a.size(), cudaMemcpyHostToDevice));
    OK(cudaMemcpy(db, b.data(), b.size(), cudaMemcpyHostToDevice));
    dim3 block(16, 16), grid((cols + 15) / 16, (rows + 15) / 16);
    std::vector<int> out((size_t)rows * cols);
    size_t bad = 0;
    for (int k = 0; k < 20; k++) {
        matmul<<<grid, block>>>(da, db, dout, rows, inner, cols);
        OK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
        if (k && k < 19) continue;          // check the first and the last
        for (int r = 0; r < rows; r += 7) for (int c = 0; c < cols; c += 101) {
            int s = 0;
            for (int i = 0; i < inner; i++) s += a[(size_t)r * inner + i] * b[(size_t)c * inner + i];
            bad += s != out[(size_t)r * cols + c];
        }
    }
    report(name, bad, 0 + (size_t)2 * 10 * ((cols + 100) / 101));
    OK(cudaFree(da)); OK(cudaFree(db)); OK(cudaFree(dout));
}

static void speed() {
    u32 *d, h = 0; const int n = 3000;
    OK(cudaMalloc(&d, 4)); OK(cudaMemset(d, 0, 4));
    double t = now();
    for (int i = 0; i < n; i++) tiny<<<1, 32>>>(d);
    OK(cudaDeviceSynchronize());
    t = now() - t;
    OK(cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost));
    report("every small step ran once", h != (u32)n, 1);
    printf("TIME small step %.1f microseconds\n", t / n * 1e6);

    u32 *a; OK(cudaMalloc(&a, N * 4));
    t = now();
    for (int i = 0; i < 1000; i++) slow_fill<<<blocks(N), 256>>>(a, N, i, 20);
    OK(cudaDeviceSynchronize());
    printf("TIME medium step %.1f microseconds\n", (now() - t) / 1000 * 1e6);

    size_t size = (size_t)256 << 20; std::vector<char> buf(size, 1); void *p;
    OK(cudaMalloc(&p, size));
    t = now(); OK(cudaMemcpy(p, buf.data(), size, cudaMemcpyHostToDevice));
    printf("TIME copy to the card %.2f GB/s\n", size / (now() - t) / 1e9);
    t = now(); OK(cudaMemcpy(buf.data(), p, size, cudaMemcpyDeviceToHost));
    printf("TIME copy from the card %.2f GB/s\n", size / (now() - t) / 1e9);
    OK(cudaFree(p)); OK(cudaFree(a)); OK(cudaFree(d));
}

static void multiply3() { multiply("multiplication, 3B model size", 3072, 8192); }
static void multiply8() { multiply("multiplication, 8B model size", 4096, 14336); }

int main(int argc, char **argv) {
    struct { const char *name; void (*run)(); } groups[] = {
        {"copies", copies}, {"padded_copies", padded_copies}, {"clearing", clearing},
        {"order_copy", order_copy}, {"order_input", order_input}, {"order_clear", order_clear},
        {"order_streams", order_streams}, {"params", params}, {"launch_error", launch_error}, {"late_error", late_error}, {"multiply3", multiply3},
        {"multiply8", multiply8}, {"speed", speed}};
    for (auto &g : groups) {
        if (argc < 2) return 3;
        if (!strcmp(argv[1], "list")) puts(g.name);
        else if (!strcmp(argv[1], g.name)) { g.run(); return failures ? 1 : 0; }
    }
    return 0;
}
