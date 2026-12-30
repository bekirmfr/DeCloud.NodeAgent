#!/usr/bin/env python3
"""GPU lab: the same AI model writes the same text directly on the card and through
GPU sharing. Different text means that sharing changes the results.

    lab.py [--models llama3.2:3b dolphin-llama3:8b] [--tokens 1000] [--old]

--old also runs the settings nodes had until June 2026 (one shared context, no waiting
for a step to finish), to see whether the garbled text of bug 23a comes back.
Needs Docker with the NVIDIA runtime. Everything it starts is removed at the end;
the downloaded models stay in the Docker volume gpu-lab-models.
"""
import argparse, json, pathlib, re, secrets, subprocess, sys, tempfile, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
NAME = "gpu-lab"
PORT = 11999            # on 127.0.0.1 only
DIRECT_IMAGE = "ollama/ollama:0.7.0"
PROMPT = "Write 40 numbered sentences about the ocean. Every sentence must tell something new."
# The same settings as the AI Chatbot template, for both ways.
SETTINGS = {
    "OLLAMA_LLM_LIBRARY": "cuda_v12", "OLLAMA_FLASH_ATTENTION": "0", "OLLAMA_KEEP_ALIVE": "-1",
    "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1", "GGML_CUDA_FORCE_MMQ": "1",
    "GGML_CUDA_DISABLE_GRAPHS": "1", "GGML_CUDA_NO_PEER_COPY": "1",
}


def docker(*args, check=True):
    r = subprocess.run(["docker", *args], capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"docker {args[0]} failed:\n{(r.stderr or r.stdout)[-3000:]}")
    return r.stdout + r.stderr


def cleanup():
    docker("rm", "-f", f"{NAME}-app", f"{NAME}-server", check=False)
    docker("network", "rm", NAME, check=False)


def api(path, body=None, timeout=1800):
    data = json.dumps(body).encode() if body is not None else None
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", data, timeout=timeout) as r:
        return json.load(r)


def start_app(shared, token=None):
    args = ["run", "-d", "--name", f"{NAME}-app", "--network", NAME, "--memory", "8g",
            "-p", f"127.0.0.1:{PORT}:11434", "-v", f"{NAME}-models:/root/.ollama"]
    for k, v in SETTINGS.items():
        args += ["-e", f"{k}={v}"]
    if shared:
        env = pathlib.Path(token) / "gpu-proxy.env"
        docker(*args, "-v", f"{env}:/etc/decloud/gpu-proxy.env:ro", f"{NAME}-customer")
    else:
        docker(*args, "--gpus", "all", DIRECT_IMAGE)
    for _ in range(60):
        try:
            return api("/api/version", timeout=2)
        except OSError:
            time.sleep(1)
    sys.exit("Ollama did not start:\n" + docker("logs", "--tail", "40", f"{NAME}-app", check=False))


def start_server(work, flags):
    """The host program with one customer. Only the lab's own network can reach it."""
    token = secrets.token_hex(32)
    (work / "tokens").mkdir(exist_ok=True)
    (work / "tokens" / "gpu-proxy-tokens").write_text(f"{token} lab-customer 0 0\n")
    docker("run", "-d", "--name", f"{NAME}-server", "--network", NAME, "--gpus", "all",
           "-v", f"{work / 'tokens'}:/var/lib/decloud:ro", f"{NAME}-server",
           "-p", "19999", "-T", "0.0.0.0", *flags)
    time.sleep(3)
    if docker("inspect", "-f", "{{.State.Running}}", f"{NAME}-server").strip() != "true":
        sys.exit("The sharing program stopped:\n" + docker("logs", f"{NAME}-server", check=False))
    ip = docker("inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                f"{NAME}-server").strip()
    (work / "gpu-proxy.env").write_text(
        f"DECLOUD_GPU_PROXY_TRANSPORT=tcp\nDECLOUD_GPU_PROXY_PORT=19999\n"
        f"DECLOUD_GPU_PROXY_HOST={ip}\nDECLOUD_GPU_PROXY_TOKEN={token}\n"
        "LD_PRELOAD=/usr/local/lib/libdecloud_cuda_shim.so\n")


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
    p.add_argument("--models", nargs="+", default=["llama3.2:3b", "dolphin-llama3:8b"])
    p.add_argument("--tokens", type=int, default=1000)
    p.add_argument("--old", action="store_true")
    p.add_argument("--need-mib", type=int, default=6500, help="free card memory required to start")
    p.add_argument("--out", default="gpu-lab-results.json")
    a = p.parse_args()

    cleanup()
    print("Building the images (slow the first time)", flush=True)
    for target in ("server", "customer"):
        docker("build", "-q", "--target", target, "-t", f"{NAME}-{target}",
               "-f", str(HERE / "Dockerfile"), str(HERE.parent))
    docker("network", "create", NAME)
    free = int(docker("run", "--rm", "--gpus", "all", "--entrypoint", "nvidia-smi", f"{NAME}-server",
                      "--query-gpu=memory.free", "--format=csv,noheader,nounits").split()[0])
    if free < a.need_mib:
        sys.exit(f"Only {free} MiB is free on the card, {a.need_mib} needed. Somebody else is using it.")

    ways = [("direct", None), ("direct again", None), ("shared", ["-t", "30", "-i", "auto"])]
    if a.old:
        ways.append(("shared, old settings", ["-t", "0", "-i", "threaded"]))
    results = {m: {} for m in a.models}
    with tempfile.TemporaryDirectory(prefix="gpu-lab-") as d:
        work = pathlib.Path(d)
        for way, flags in ways:
            if flags:
                start_server(work, flags)
            start_app(bool(flags), work)
            for m in a.models:
                if way == "direct":
                    print(f"Downloading {m} if needed", flush=True)
                    api("/api/pull", {"model": m, "stream": False}, timeout=7200)
                r = results[m][way] = write_text(m, a.tokens)
                print(f"{m:20} {way:22} {r['tokens']} tokens, {r['speed']:.1f} a second", flush=True)
                pathlib.Path(a.out).write_text(json.dumps(results, indent=1))
                api("/api/generate", {"model": m, "keep_alive": 0})
            docker("rm", "-f", f"{NAME}-app", f"{NAME}-server", check=False)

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
                share = r[way]["speed"] / r["direct"]["speed"]
                print(f"  {'PASS' if good else 'FAIL'}  {m}, {way}: {why}; speed {share:.0%} of direct")
                ok &= good or way != "shared"
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup()
