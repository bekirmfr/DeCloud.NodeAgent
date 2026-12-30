# Images of the GPU lab. Build context: src/gpu-proxy. See lab/README.md.

# The guest libraries, built on Ubuntu 20.04 like the release does, so they load in old guests.
FROM ubuntu:20.04 AS shims
RUN apt-get update -qq && apt-get install -y -qq gcc make libc6-dev linux-libc-dev >/dev/null
COPY . /src
RUN cd /src && rm -rf build && make all-shims

# The host program, built like install.sh does on a node: Ubuntu 24.04 and its own CUDA toolkit.
# It is called gpu-lab-server on purpose: a node agent on the same machine kills every
# process whose command line contains the real program's name.
FROM ubuntu:24.04 AS server
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive \
    apt-get install -y -qq --no-install-recommends gcc make libc6-dev nvidia-cuda-toolkit >/dev/null
COPY . /src
RUN cd /src && rm -rf build && make daemon CUDA_HOME=/usr && mv build/gpu-proxy-daemon /usr/local/bin/gpu-lab-server && rm -rf /src
# Docker puts the machine's own driver in at run time. The package's copy would hide it.
RUN rm -f /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/lib/x86_64-linux-gnu/libnvidia-ml.so* && ldconfig
ENV LD_LIBRARY_PATH=/usr/lib/wsl/lib PATH=/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib
ENTRYPOINT ["/usr/local/bin/gpu-lab-server"]

# The customer's side: the Ollama version our AI Chatbot template uses, with the guest
# libraries put in place the way that template does it.
FROM ollama/ollama:0.7.0 AS customer
COPY --from=shims /src/build/ /tmp/build/
RUN set -e; b=/tmp/build; l=/usr/local/lib; o=/usr/lib/ollama/cuda_v12; s=/usr/lib/x86_64-linux-gnu; \
    cp $b/libdecloud_cuda_shim.so $b/libcublas_stub.so $b/libcuda.so.1 $b/libnvidia-ml.so.1 $l/; \
    rm -f $o/libcudart.so.12 $o/libcublas.so.12 $o/libcublasLt.so.12; \
    cp $b/libdecloud_cuda_shim.so $o/libcudart.so.12; \
    cp $b/libcublas_stub.so $o/libcublas.so.12; \
    cp $b/libdecloud_cuda_shim.so $o/libcublasLt.so.12; \
    cp $b/libcuda.so.1 $b/libnvidia-ml.so.1 $s/; \
    ldconfig; rm -rf $b
ENV LD_LIBRARY_PATH=/usr/local/lib LD_PRELOAD=/usr/local/lib/libdecloud_cuda_shim.so
