#!/bin/bash
# Holds the WSL distro open while the Stage 2 chain runs (WSL can stop an idle distro).
while pgrep -f run_stage2_baseline.sh > /dev/null; do sleep 60; done
