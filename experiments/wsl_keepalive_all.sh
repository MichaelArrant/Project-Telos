#!/bin/bash
# Holds the WSL distro open while any Stage 2 job script runs (WSL can stop an idle distro).
while pgrep -f "run_stage2_" > /dev/null; do sleep 60; done
