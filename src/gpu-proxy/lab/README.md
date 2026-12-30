# GPU lab

Two tests, both beside a running node without disturbing it. Start with the first.

## 1. Small checks, no downloads

    ./checks.sh

A small program copies data, orders work and multiplies tables the way an AI model does, first
directly on the card and then through GPU sharing. It also shows the speed of both, and repeats
the test with the settings nodes had until June 2026. Needs nvcc, g++, make and an NVIDIA card.

    ./checks.sh customers

Two customers share the card. One tries to read, change, clear and free the other's memory, and
both try to get past the memory and time limits. It repeats this without a separate process for
each program, where the attacks should work: that shows that the checks can fail.

## 2. A real AI model, about 6.4 GB to download

    python3 lab.py            # an 8B model writes 1000 tokens, directly and shared
    python3 lab.py --old      # also the settings from before June 2026 (bug 23a)

Runs the same job directly on the card and through GPU sharing, and compares the answers. Needs
a node's machine with a whole NVIDIA card (8 GB is enough) and Docker with the NVIDIA runtime. It
uses the guest libraries installed there, so it tests what customers get. No VMs and no root.
It has its own program, port and access token, never touches the node's sharing program, and
stops if the card is already in use. While it runs it needs most of the card's memory, so
customers' GPU work would be disturbed.
