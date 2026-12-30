# GPU lab

Runs the same job directly on the card and through GPU sharing, and compares the answers.
Needs one Linux or WSL machine with a whole NVIDIA card (8 GB is enough), Docker with the
NVIDIA runtime, Python 3 and about 20 GB of disk. No VMs and no root.

    python3 lab.py            # a 3B and an 8B model, 1000 tokens each
    python3 lab.py --old      # also the settings from before June 2026 (bug 23a)

Safe beside a running node: it uses its own containers, network and access token, never
touches the node's sharing program, and stops if the card is already in use. While it runs
it needs most of the card's memory, so customers' GPU work would be disturbed.
