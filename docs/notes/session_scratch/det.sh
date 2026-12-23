cd /mnt/c/Users/Michael/Project-Telos
export PYTHONPATH=src XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_deterministic_ops=true
for n in det_a det_b; do
  ~/telos-mjx/bin/python -m telos_sac.train --env pendulum --run-name sac_jax_pendulum_s0_$n --seed 0 --total-steps 20000 --eval-every 2000 --buffer-size 100000 --checkpoint false 2>&1 | grep finished
done
cut -d, -f1,3,4 runs/sac_jax_pendulum_s0_det_a/evals.csv > /tmp/a
cut -d, -f1,3,4 runs/sac_jax_pendulum_s0_det_b/evals.csv > /tmp/b
diff /tmp/a /tmp/b && echo IDENTICAL
tail -1 /tmp/a
