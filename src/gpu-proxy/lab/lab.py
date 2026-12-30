#!/usr/bin/env python3
"""GPU lab: the same AI model writes the same text directly on the card and through
GPU sharing. Different text means that sharing changes the results.

    lab.py [--models dolphin-llama3:8b] [--tokens 1000] [--old]

--old also runs the settings nodes had until June 2026 (one shared context, no waiting
for a step to finish), to see whether the garbled text of bug 23a comes back.
Needs what checks.sh needs, Docker with the NVIDIA runtime, and the guest libraries a node
has installed for its VMs. Everything it starts is removed at the end; the downloaded
models stay in the Docker volume gpu-lab-models.
"""
import argparse, json, os, pathlib, re, resource, secrets, shutil, signal, socket, subprocess, sys, tempfile, threading, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
NAME = "gpu-lab"
PORT, SERVER_PORT = 11999, 19999            # on 127.0.0.1 only
IMAGE = "ollama/ollama:0.7.0"               # the version our AI Chatbot template uses
PROMPT = "Write 40 numbered sentences about the ocean. Every sentence must tell something new."
# The same settings as the AI Chatbot template, for both ways.
SETTINGS = {
    "OLLAMA_LLM_LIBRARY": "cuda_v12", "OLLAMA_FLASH_ATTENTION": "0", "OLLAMA_KEEP_ALIVE": "-1",
    "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1", "GGML_CUDA_FORCE_MMQ": "1",
    "GGML_CUDA_DISABLE_GRAPHS": "1", "GGML_CUDA_NO_PEER_COPY": "1",
}

# Puts the guest libraries in place the way that template does it.
AS_CUSTOMER = """set -e; b=/shims; l=/usr/local/lib; o=/usr/lib/ollama/cuda_v12; s=/usr/lib/x86_64-linux-gnu
cp $b/libdecloud_cuda_shim.so $b/libcublas_stub.so $b/libcuda.so.1 $b/libnvidia-ml.so.1 $l/
rm -f $o/libcudart.so.12 $o/libcublas.so.12 $o/libcublasLt.so.12
cp $b/libdecloud_cuda_shim.so $o/libcudart.so.12
cp $b/libcublas_stub.so $o/libcublas.so.12
cp $b/libdecloud_cuda_shim.so $o/libcublasLt.so.12
cp $b/libcuda.so.1 $b/libnvidia-ml.so.1 $s/
ldconfig
export LD_LIBRARY_PATH=$l LD_PRELOAD=$l/libdecloud_cuda_shim.so
exec /bin/ollama serve"""
server = None


def docker(*args, check=True):
    r = subprocess.run(["docker", *args], capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"docker {args[0]} failed:\n{(r.stderr or r.stdout)[-3000:]}")
    return r.stdout + r.stderr


def cleanup():
    global server
    docker("rm", "-f", f"{NAME}-app", check=False)
    if server:
        server.terminate()
        server.wait()
    server = None


def api(path, body=None, timeout=1800):
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", data, timeout=timeout) as r:
        return json.load(r)


def start_app(shared, work, shims):
    args = ["run", "-d", "--name", f"{NAME}-app", "--network", "host", "--memory", "8g",
            "-e", f"OLLAMA_HOST=127.0.0.1:{PORT}", "-v", f"{NAME}-models:/root/.ollama"]
    for k, v in SETTINGS.items():
        args += ["-e", f"{k}={v}"]
    if shared:
        docker(*args, "-v", f"{work / 'gpu-proxy.env'}:/etc/decloud/gpu-proxy.env:ro",
               "-v", f"{shims}:/shims:ro", "--entrypoint", "sh", IMAGE, "-c", AS_CUSTOMER)
    else:
        docker(*args, "--gpus", "all", IMAGE)
    for _ in range(60):
        try:
            return api("/api/version", timeout=2)
        except OSError:
            time.sleep(1)
    sys.exit("Ollama did not start:\n" + docker("logs", "--tail", "40", f"{NAME}-app", check=False))


def build_server(work):
    """The host program, built like install.sh does on a node, but with its key file in our own
    folder and another name: a node agent stops every process that has the real name."""
    src = work / "src"
    for d in ("daemon", "proto"):
        shutil.copytree(HERE.parent / d, src / d)
    shutil.copy(HERE.parent / "Makefile", src)
    code = src / "daemon" / "gpu_proxy_daemon.c"
    real = "/var/lib/decloud/gpu-proxy-tokens"
    if real not in code.read_text():
        sys.exit("The key file path has moved in the program")
    code.write_text(code.read_text().replace(real, str(work / "tokens")))
    cuda = os.environ.get("CUDA_HOME") or ("/usr/local/cuda" if os.path.isdir("/usr/local/cuda/include") else "/usr")
    r = subprocess.run(["make", "-C", str(src), "daemon", f"CUDA_HOME={cuda}"], capture_output=True, text=True)
    if r.returncode:
        sys.exit("The sharing program did not build:\n" + r.stderr[-3000:])
    os.rename(src / "build" / "gpu-proxy-daemon", work / "gpu-lab-server")


def start_server(work, flags):
    """The host program with one customer. Only this machine can reach it."""
    global server
    token = secrets.token_hex(32)
    for name, text in (("tokens", f"{token} lab-customer 0 0\n"),
                       ("gpu-proxy.env", f"DECLOUD_GPU_PROXY_TRANSPORT=tcp\nDECLOUD_GPU_PROXY_PORT={SERVER_PORT}\n"
                                         f"DECLOUD_GPU_PROXY_HOST=127.0.0.1\nDECLOUD_GPU_PROXY_TOKEN={token}\n")):
        (work / name).write_text(text)
    env = dict(os.environ)
    if os.path.isdir("/usr/lib/wsl/lib"):  # the real driver on WSL
        env["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib:" + env.get("LD_LIBRARY_PATH", "")
    # Its own session, because it stops its whole process group when it ends. No crash dumps:
    # WSL would write 250 MB for each.
    server = subprocess.Popen(["stdbuf", "-oL", str(work / "gpu-lab-server"), "-p", str(SERVER_PORT), "-T", "127.0.0.1", *flags],
                              stdout=open(work / "server.log", "w"), stderr=subprocess.STDOUT, env=env,
                              start_new_session=True,
                              preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (1, 1)))
    for _ in range(100):
        if server.poll() is not None:
            break
        try:
            return socket.create_connection(("127.0.0.1", SERVER_PORT), 1).close()
        except OSError:
            time.sleep(0.1)
    sys.exit("The sharing program did not start:\n" + (work / "server.log").read_text()[-3000:])


def write_text(model, tokens):
    r = api("/api/generate", {"model": model, "prompt": PROMPT, "stream": False,
                              "options": {"temperature": 0, "seed": 1, "num_predict": tokens,
                                          "num_ctx": 2048, "num_gpu": 999}})
    ps = next(m for m in api("/api/ps")["models"] if m["name"] == model)
    return {"text": r["response"], "tokens": r["eval_count"],
            "speed": r["eval_count"] / (r["eval_duration"] / 1e9),
            "on_card": ps["size_vram"] / ps["size"]}


def garbled(text):
    """Bug 23a's mark: the letter G on its own or glued into words."""
    return len(re.findall(r"\bG\b|\u0120|[a-z]G|GG", text))


def card(what):
    smi = "/usr/lib/wsl/lib/nvidia-smi" if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else "nvidia-smi"
    return subprocess.check_output([smi, f"--query-gpu={what}", "--format=csv,noheader,nounits"], text=True).split("\n")[0].strip()


class Watch:
    """The card's power limit and load while a model writes. A laptop can cut the limit to a
    fraction at any moment, and a speed measured then says nothing about sharing."""
    def __enter__(self):
        self.seen, self.done = [], threading.Event()
        self.thread = threading.Thread(target=self.look)
        self.thread.start()
        return self

    def look(self):
        while not self.done.wait(2):
            try:
                self.seen.append([float(x) for x in card(
                    "enforced.power.limit,utilization.gpu,clocks.gr,temperature.gpu").split(",")])
            except (ValueError, subprocess.SubprocessError):
                pass  # the driver has no number at times, for example while the card wakes up

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()

    def summary(self):
        limits, load, clock, heat = zip(*self.seen) if self.seen else ([0], [0], [0], [0])
        mean = lambda v: sum(v) / len(v)
        return {"least_watts": min(limits), "busy": mean(load), "clock": mean(clock), "heat": max(heat)}


def compare(direct, shared):
    if shared["on_card"] < 1:
        return False, f"only {shared['on_card']:.0%} of the model was on the card, so this proves nothing"
    marks = garbled(shared["text"]) - garbled(direct["text"])
    if shared["text"] == direct["text"]:
        return True, "same text"
    a, b = direct["text"], shared["text"]
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return False, (f"text differs from character {at} of {len(a)}, {max(marks, 0)} garbling marks\n"
                   f"      direct: {a[max(0, at - 40):at + 60]!r}\n      shared: {b[max(0, at - 40):at + 60]!r}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["dolphin-llama3:8b"])
    p.add_argument("--tokens", type=int, default=1000)
    p.add_argument("--old", action="store_true")
    p.add_argument("--need-mib", type=int, default=6500, help="free card memory required to start")
    p.add_argument("--shims", default="/usr/local/lib/decloud-gpu-shim", help="folder with the guest libraries")
    p.add_argument("--out", default="gpu-lab-results.json")
    a = p.parse_args()

    docker("rm", "-f", f"{NAME}-app", check=False)
    if not os.path.isfile(f"{a.shims}/libcublas_stub.so"):
        sys.exit(f"No guest libraries in {a.shims}. A node with a graphics card has them there; see --shims.")
    free = int(card("memory.free"))
    if free < a.need_mib:
        sys.exit(f"Only {free} MiB is free on the card, {a.need_mib} needed. Somebody else is using it.")

    ways = [("direct", None), ("shared", ["-t", "30", "-i", "auto"]), ("direct again", None)]
    if a.old:
        ways.append(("shared, old settings", ["-t", "0", "-i", "threaded"]))
    results = {m: {} for m in a.models}
    with tempfile.TemporaryDirectory(prefix="gpu-lab-") as d:
        work = pathlib.Path(d)
        build_server(work)
        print(f"Downloading {IMAGE} if needed", flush=True)
        if docker("images", "-q", IMAGE).strip() == "":
            docker("pull", "-q", IMAGE)
        for way, flags in ways:
            if flags:
                start_server(work, flags)
            start_app(bool(flags), work, a.shims)
            for m in a.models:
                if way == "direct":
                    print(f"Downloading {m} if needed", flush=True)
                    api("/api/pull", {"model": m, "stream": False}, timeout=7200)
                with Watch() as watch:
                    r = write_text(m, a.tokens)
                r.update(watch.summary())
                results[m][way] = r
                print(f"{m:20} {way:22} {r['tokens']} tokens, {r['speed']:.1f} a second; card {r['busy']:.0f}% busy at "
                      f"{r['clock']:.0f} MHz, up to {r['heat']:.0f} degrees, limit never under {r['least_watts']:.0f} watts", flush=True)
                pathlib.Path(a.out).write_text(json.dumps(results, indent=1))
                api("/api/generate", {"model": m, "keep_alive": 0})
            docker("rm", "-f", f"{NAME}-app", check=False)
            if flags:  # the program's totals for each connection: steps, and the time it waited for them
                time.sleep(2)
                lines = (work / "server.log").read_text().splitlines()
                for l in [l for l in lines if "ERROR" in l][:5] + [l for l in lines if "final stats" in l and "kernels=0 " not in l]:
                    print("      host: " + l)
            cleanup()

    ok = True
    print("\nResult")
    for m, r in results.items():
        steady, why = compare(r["direct"], r["direct again"])
        if not steady:
            print(f"  {m}: the card itself gives two answers, so no comparison: {why}")
            ok = False
            continue
        for way in r:
            if way.startswith("shared"):
                good, why = compare(r["direct"], r[way])
                d = r["direct"]
                same = min(d["least_watts"], r[way]["least_watts"]) > 0.85 * max(d["least_watts"], r[way]["least_watts"])
                speed = (f"speed {r[way]['speed'] / d['speed']:.0%} of direct" if same else
                         f"speed unknown, because the card's limit went from {d['least_watts']:.0f} to {r[way]['least_watts']:.0f} watts")
                print(f"  {'PASS' if good else 'FAIL'}  {m}, {way}: {why}; {speed}")
                ok &= good or way != "shared"
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    try:
        main()
    finally:
        cleanup()
