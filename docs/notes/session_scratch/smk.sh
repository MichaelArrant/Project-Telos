cd /mnt/c/Users/Michael/Project-Telos
for K in 1 4; do
JAX_PLATFORMS=cpu PYTHONPATH=src timeout 900 ~/telos-mjx/bin/python -m telos_sac.train --env pendulum --run-name smoke_k$K --num-envs 8 --total-steps 16000 --learning-starts 1000 --chunk-vec-steps 100 --eval-every 4000 --collect-per-update $K --buffer-size 100000 2>&1 | grep -v -i warn | tail -2
tail -1 runs/smoke_k$K/evals.csv | cut -d, -f1,3; python3 -c "import json;d=json.load(open('runs/smoke_k$K/run_summary.json'));print('updates',d['grad_updates'])"
done
