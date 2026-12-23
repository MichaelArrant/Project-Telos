cd /mnt/c/Users/Michael/Project-Telos
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONPATH=src ~/telos-mjx/bin/python -m pytest -q tests/test_sac_math.py 2>&1 | tail -3
