cd /mnt/c/Users/Michael/Project-Telos
~/telos-mjx/bin/python experiments/mjx/_diag_nan_sac.py 2>&1 | grep -v warp
XLA_FLAGS=--xla_gpu_deterministic_ops=true ~/telos-mjx/bin/python experiments/mjx/_diag_nan_sac.py 2>&1 | grep -v warp
