#!/bin/bash
# Holds the WSL distro open while the Phase 3 training queue runs (WSL can stop an idle distro).
while pgrep -f "run_phase3_" > /dev/null; do sleep 60; done
