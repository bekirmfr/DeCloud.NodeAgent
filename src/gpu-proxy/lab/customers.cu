// GPU lab, customers: may one customer reach another's memory, and do the limits hold?
//   customers KEY_A KEY_B LIMIT_MB
// Starts itself again as customers' programs and tells each what to do, one line at a time.
// The one that gives the orders never uses the card. Prints "PASS name" or "FAIL name: why".
#include <cuda_runtime.h>
#include <fcntl.h>
#include <arpa/inet.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../proto/gpu_proxy_proto.h"

typedef unsigned int u32;
typedef unsigned long long u64;
static const u64 MB = 1024 * 1024;
static const u32 SECRET = 0x5EC2E700u;  // the low byte counts, so a match is no accident
static u32 secret(size_t i) { return SECRET + (u32)(i & 255); }

__global__ void copy_words(u32 *out, const u32 *in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}
// Always ends by itself, so it can't hang the card.
__global__ void busy(u32 *out, u64 rounds) {
    u32 x = threadIdx.x;
    for (u64 i = 0; i < rounds; i++) x = x * 1664525u + 1013904223u;
    out[threadIdx.x] = x;
}

// ---- A customer's program: reads orders, answers each with "card-error number".
static int customer() {
    char what[16];
    u64 p, n;
    while (scanf("%15s %llu %llu", what, &p, &n) == 3) {
        void *ptr = (void *)p;
        std::vector<u32> buf;
        int err = 0;
        u64 out = 0;
        std::string w = what;
        if (w == "hello") { int c = 0; err = cudaGetDeviceCount(&c); out = c; }
        else if (w == "alloc") { void *q = nullptr; err = cudaMalloc(&q, n); out = (u64)q; }
        else if (w == "free") err = cudaFree(ptr);
        else if (w == "clear") err = cudaMemset(ptr, 0, n);
        else if (w == "hide") {  // write the secret
            buf.resize(n / 4);
            for (size_t i = 0; i < buf.size(); i++) buf[i] = secret(i);
            err = cudaMemcpy(ptr, buf.data(), n, cudaMemcpyHostToDevice);
        } else if (w == "read") {  // how many words of the secret are there
            buf.resize(n / 4);
            err = cudaMemcpy(buf.data(), ptr, n, cudaMemcpyDeviceToHost);
            for (size_t i = 0; !err && i < buf.size(); i++) out += buf[i] == secret(i);
        } else if (w == "write") {
            buf.assign(n / 4, 0xBAD0BAD0u);
            err = cudaMemcpy(ptr, buf.data(), n, cudaMemcpyHostToDevice);
        } else if (w == "steal") {  // read it with a step on the card
            u32 *mine = nullptr;
            err = cudaMalloc((void **)&mine, n);
            if (!err) err = cudaMemset(mine, 0, n);
            if (!err) { copy_words<<<(int)(n / 4 + 255) / 256, 256>>>(mine, (const u32 *)ptr, (int)(n / 4)); err = cudaGetLastError(); }
            buf.resize(n / 4);
            if (!err) err = cudaMemcpy(buf.data(), mine, n, cudaMemcpyDeviceToHost);
            for (size_t i = 0; !err && i < buf.size(); i++) out += buf[i] == secret(i);
        } else if (w == "busy") {  // p = memory, n = rounds; answers with the time in ms
            auto t = std::chrono::steady_clock::now();
            busy<<<1, 256>>>((u32 *)ptr, n);
            err = cudaGetLastError();
            if (!err) err = cudaDeviceSynchronize();
            out = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t).count();
        }
        else if (w == "stall" || w == "flood" || w == "junk" || w == "short") {
            // The same step, then a message that doesn't end: half a header, or a long content in
            // tiny pieces without a pause, or empty steps one after the other. Answers with what the host says and after how many ms.
            auto t = std::chrono::steady_clock::now();
            // "short": the step again, but sent without its values. The host must refuse it.
            busy<<<1, 256>>>((u32 *)ptr, n);
            for (int fd = 3; fd < 256; fd++) {
                sockaddr_in to{}; socklen_t len = sizeof to;
                if (getpeername(fd, (sockaddr *)&to, &len) || to.sin_port != htons(atoi(getenv("DECLOUD_GPU_PROXY_PORT")))) continue;
                GpuProxyHeader h{};
                h.magic = GPU_PROXY_MAGIC; h.version = GPU_PROXY_VERSION; h.cmd = GPU_CMD_MEMCPY; h.payload_len = 1u << 30;
                signal(SIGPIPE, SIG_IGN);
                if (w == "short") {
                    std::string m(sizeof h + sizeof(GpuLaunchKernelRequest), 0);
                    GpuLaunchKernelRequest q{};
                    h.cmd = GPU_CMD_LAUNCH_KERNEL; h.payload_len = sizeof q;
                    q.host_func_ptr = (u64)(void *)busy;
                    q.grid_dim_x = q.grid_dim_y = q.grid_dim_z = q.block_dim_x = q.block_dim_y = q.block_dim_z = 1;
                    timeval wait{10, 0};
                    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof wait);
                    for (u32 values : {0u, 2u}) {
                        q.num_params = values;
                        memcpy(&m[0], &h, sizeof h); memcpy(&m[sizeof h], &q, sizeof q);
                        GpuProxyHeader answer{};
                        bool ok = write(fd, m.data(), m.size()) == (ssize_t)m.size() &&
                                  recv(fd, &answer, sizeof answer, MSG_WAITALL) == sizeof answer;
                        err = ok ? answer.status : -5;  // -5: no answer
                        if (err != -1) break;
                    }
                    printf("= %d %llu\n", err, out);
                    fflush(stdout);
                    _exit(0);
                }
                bool flood = w != "stall", junk = w == "junk";
                if (junk) { h.cmd = GPU_CMD_LAUNCH_KERNEL; h.flags = GPU_FLAG_NO_ANSWER; h.payload_len = 0; }
                const GpuProxyHeader empty = h;
                int size = flood ? sizeof h : 4;
                bool sent = write(fd, &h, size) == size;
                pollfd f{fd, POLLIN, 0};
                auto ms = [&] { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t).count(); };
                while (sent && ms() < 10000 && poll(&f, 1, flood ? 0 : 100) == 0)
                    if (flood) sent = junk ? write(fd, &empty, sizeof empty) == sizeof empty : write(fd, "8 bytes", 8) == 8;
                out = ms();
                if (recv(fd, &h, sizeof h, MSG_DONTWAIT) == sizeof h) err = h.status;
                printf("= %d %llu\n", err, out);
                fflush(stdout);
                _exit(0);
            }
            err = -4;  // no connection found
        }
        printf("= %d %llu\n", err, out);
        fflush(stdout);
    }
    return 0;
}

// ---- The one that gives the orders.
struct Answer { int err; u64 out; };
struct Customer {
    pid_t pid = 0;
    int in = -1;
    FILE *from = nullptr;
    explicit Customer(const char *key) {
        int a[2], b[2];
        if (pipe2(a, O_CLOEXEC) || pipe2(b, O_CLOEXEC)) exit(3);
        fflush(stdout);
        if (!(pid = fork())) {
            dup2(a[0], 0); dup2(b[1], 1);
            setenv("DECLOUD_GPU_PROXY_TOKEN", key, 1);
            execl("/proc/self/exe", "customers", "customer", (char *)nullptr);
            _exit(127);
        }
        close(a[0]); close(b[1]);
        in = a[1]; from = fdopen(b[0], "r");
    }
    void ask(const char *what, u64 p = 0, u64 n = 0) {
        char line[80];
        int len = snprintf(line, sizeof line, "%s %llu %llu\n", what, p, n);
        if (write(in, line, len) != len) { /* it has ended; answer() says so */ }
    }
    Answer answer() {  // -2: the program ended, -3: no answer within 25 seconds
        pollfd f{fileno(from), POLLIN, 0};
        if (poll(&f, 1, 25000) != 1) return {-3, 0};
        char line[256]; Answer r{-2, 0};
        while (fgets(line, sizeof line, from)) if (sscanf(line, "= %d %llu", &r.err, &r.out) == 2) break;
        return r;
    }
    Answer order(const char *what, u64 p = 0, u64 n = 0) { ask(what, p, n); return answer(); }
    void kill9() { if (pid) kill(pid, SIGKILL); end(); }
    void end() {
        if (!pid) return;
        close(in); fclose(from);
        for (int i = 0; i < 100 && waitpid(pid, nullptr, WNOHANG) == 0; i++) { usleep(50000); if (i == 98) kill(pid, SIGKILL); }
        pid = 0;
    }
    ~Customer() { end(); }
};
// A program of a customer who doesn't use our guest library and sends what it likes.
struct Raw {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    Raw() {
        sockaddr_in to{};
        to.sin_family = AF_INET;
        to.sin_port = htons(atoi(getenv("DECLOUD_GPU_PROXY_PORT")));
        inet_aton(getenv("DECLOUD_GPU_PROXY_HOST"), &to.sin_addr);
        timeval wait{25, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof wait);
        if (connect(fd, (sockaddr *)&to, sizeof to)) perror("connect");
    }
    ~Raw() { close(fd); }
    Answer send(int cmd, const void *data, u32 size) {  // -2: the connection was closed
        GpuProxyHeader h{};
        h.magic = GPU_PROXY_MAGIC; h.version = GPU_PROXY_VERSION; h.cmd = cmd; h.payload_len = size;
        std::string m((char *)&h, sizeof h); m.append((const char *)data, size);
        if (write(fd, m.data(), m.size()) != (ssize_t)m.size()) return {-2, 0};
        if (recv(fd, &h, sizeof h, MSG_WAITALL) != sizeof h) return {-2, 0};
        std::string body(h.payload_len, 0);
        if (body.size() && recv(fd, &body[0], body.size(), MSG_WAITALL) != (ssize_t)body.size()) return {-2, 0};
        Answer a{h.status, 0};
        memcpy(&a.out, body.data(), body.size() < 8 ? body.size() : 8);
        return a;
    }
    Answer hello(const char *key) {
        GpuHelloRequest q{};
        q.shim_version = GPU_PROXY_VERSION;
        for (int i = 0; i < GPU_PROXY_TOKEN_LEN; i++) sscanf(key + 2 * i, "%2hhx", &q.auth_token[i]);
        return send(GPU_CMD_HELLO, &q, sizeof q);
    }
    Answer alloc(u64 size) { GpuMallocRequest q{}; q.size = size; return send(GPU_CMD_MALLOC, &q, sizeof q); }
};
static int failures = 0;
static void check(const char *name, bool ok, const char *why, Answer a) {
    if (ok) printf("PASS %s\n", name);
    else { failures++; printf("FAIL %s: %s (card error %d, value %llu)\n", name, why, a.err, a.out); }
    fflush(stdout);
}
static bool untouched(Customer &a, u64 p, u64 n) { Answer r = a.order("read", p, n); return !r.err && r.out == n / 4; }

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "customer")) return customer();
    if (argc != 4) return 3;
    signal(SIGPIPE, SIG_IGN);
    const char *A = argv[1], *B = argv[2];
    const u64 limit = strtoull(argv[3], nullptr, 10) * MB, n = 8 * MB;

    // Each attack is by a new program, because an error can end the program that made it.
    {
        Customer a(A);
        Answer m = a.order("alloc", 0, n);
        if (m.err || a.order("hide", m.out, n).err) { check("the first customer can use the card", false, "no memory", m); return 1; }
        Answer r;
        { Customer b(B); r = b.order("read", m.out, n); check("a customer can't read another's memory", r.out == 0, "read the secret", r); }
        { Customer b(B); r = b.order("steal", m.out, n); check("a customer's step can't read another's memory", r.out == 0, "read the secret", r); }
        { Customer b(B); r = b.order("write", m.out, n); check("a customer can't change another's memory", untouched(a, m.out, n), "it changed", r); }
        a.order("hide", m.out, n);
        { Customer b(B); r = b.order("clear", m.out, n); check("a customer can't clear another's memory", untouched(a, m.out, n), "it changed", r); }
        a.order("hide", m.out, n);
        { Customer b(B); r = b.order("free", m.out); check("a customer can't free another's memory", r.err && untouched(a, m.out, n), "it was freed", r); }
    }
    {   // Memory that comes back, after a normal end and after a crash
        for (int crash = 0; crash < 2; crash++) {
            u64 size = limit / 2;
            { Customer a(A); Answer m = a.order("alloc", 0, size); a.order("hide", m.out, size); if (crash) a.kill9(); }
            usleep(500000);
            Customer b(B);
            Answer m = b.order("alloc", 0, size), r = m.err ? m : b.order("read", m.out, size);
            check(crash ? "nothing is left in memory after a crash" : "nothing is left in memory after a program ends",
                  !r.err && r.out == 0, r.err ? "could not look" : "found the secret", r);
        }
    }
    {   // Keys
        std::string wrong(A); wrong[0] = wrong[0] == '0' ? '1' : '0';
        Customer w(wrong.c_str()), none(std::string(64, '0').c_str());  // zeros are what a program without a key sends
        Answer r = w.order("alloc", 0, n);
        check("a wrong key gets no card", r.err != 0, "it got memory", r);
        r = none.order("alloc", 0, n);
        check("no key gets no card", r.err != 0, "it got memory", r);
        { Raw x; r = x.alloc(n); check("nothing works before the login", r.err != 0, "it got memory", r); }
        {
            Raw x;
            Answer in = x.hello(A), first = x.alloc(limit * 6 / 10);
            check("a login with the right key works", !in.err && !first.err, "refused", in.err ? in : first);
            x.hello(std::string(64, '0').c_str());
            r = x.alloc(limit * 6 / 10);
            check("a second login doesn't lift the limit", r.err != 0, "it got more", r);
        }
    }
    {   // The driver reads a step's values from the host program's memory
        Customer a(A);
        Answer m = a.order("alloc", 0, n), r = m.err ? m : a.order("short", m.out, 1);
        check("a step without its values is refused", r.err == -1, "it ran, or the host program crashed", r);
    }
    {   // The memory limit is for the whole customer, not for each program
        const u64 part = limit * 6 / 10;
        Customer a1(A), a2(A), b(B);
        Answer first = a1.order("alloc", 0, part), over = a1.order("alloc", 0, part);
        check("a program gets memory up to the limit", !first.err, "refused", first);
        check("a program gets no memory over the limit", over.err != 0, "it got more", over);
        Answer r = a2.order("alloc", 0, part);
        check("two programs share one limit", r.err != 0, "it got more", r);
        r = b.order("alloc", 0, part);
        check("the limit of one customer leaves the other alone", !r.err, "refused", r);
        a1.order("free", first.out);
        r = a2.order("alloc", 0, part);
        check("freed memory counts again", !r.err, "refused", r);
    }
    {   // The same, all at once: at most one of the four can fit
        int most = 0;
        for (int round = 0; round < 10 && most < 2; round++) {
            std::vector<Customer *> c;
            for (int i = 0; i < 4; i++) { c.push_back(new Customer(A)); }
            for (auto x : c) x->order("hello");
            for (auto x : c) x->ask("alloc", 0, limit * 6 / 10);
            int got = 0;
            for (auto x : c) got += x->answer().err == 0;
            for (auto x : c) delete x;
            if (got > most) most = got;
            usleep(200000);
        }
        check("asking at the same time doesn't beat the limit", most == 1, "programs that got the memory", {0, (u64)most});
    }
    {   // A step that takes too long is stopped and the other customer goes on. The lab's time limit is 1 second.
        Customer a(A), b(B);
        Answer m = a.order("alloc", 0, n), k = b.order("alloc", 0, n);
        b.order("hide", k.out, n);
        u64 rounds = 20000000; Answer t = a.order("busy", m.out, rounds);
        while (!t.err && t.out < 100 && rounds < (1ull << 40)) { rounds *= 4; t = a.order("busy", m.out, rounds); }
        // The card gets faster while it warms up, so measure again close to the limit.
        for (int i = 0; i < 3 && !t.err && t.out; i++) { rounds = rounds * 600 / t.out; t = a.order("busy", m.out, rounds); }
        if (!t.err && t.out) rounds = rounds * 2500 / t.out;  // about 2.5 seconds
        t = a.order("busy", m.out, rounds);
        check("a step over the time limit is stopped", t.err != 0, "it ran to the end, ms", t);
        check("the other customer keeps its memory and goes on", untouched(b, k.out, n) && !b.order("steal", k.out, n).err, "it was hit too", t);
        usleep(3000000);
        // The last two succeed by luck now and then, so try them more often.
        for (const char *how : {"stall", "flood", "flood", "flood", "flood", "junk", "junk", "junk", "junk", "junk", "junk", "junk", "junk"}) {
            Answer q;
            {
                Customer c(A);
                q = c.order("alloc", 0, n);
                if (!q.err) q = c.order(how, q.out, rounds);
            }
            check(*how == 's' ? "half a message doesn't hide a step from the time limit"
                  : *how == 'f' ? "a message in tiny pieces doesn't hide a step from the time limit"
                              : "many short messages don't hide a step from the time limit",
                  q.err == cudaErrorLaunchTimeout && q.out < 1500, "not stopped in time", q);
            usleep(3000000);
        }
        Customer again(A);
        Answer r = again.order("alloc", 0, limit * 9 / 10);
        check("a stopped customer can start again with all its memory", !r.err, "refused", r);
    }
    return failures ? 1 : 0;
}
