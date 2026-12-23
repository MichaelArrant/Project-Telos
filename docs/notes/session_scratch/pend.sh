cd /mnt/c/Users/Michael/Project-Telos
export PYTHONPATH=src XLA_PYTHON_CLIENT_PREALLOCATE=false
for s in 1 2; do
  ~/telos-mjx/bin/python -m telos_sac.train --env pendulum --run-name sac_jax_pendulum_s$s --seed $s --total-steps 20000 --eval-every 2000 --buffer-size 100000 --checkpoint false 2>&1 | grep -E 'steps  eval|finished'
done
