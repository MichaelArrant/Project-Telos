cd /mnt/c/Users/Michael/Project-Telos
rm -rf runs/smoke_pend_check2 runs/smoke_hum
JAX_PLATFORMS=cpu ~/telos-mjx/bin/python -m pytest -q -p no:cacheprovider tests 2>&1 | tail -1
PYTHONPATH=src ~/telos-mjx/bin/python -m telos_sac.train --env pendulum --run-name smoke_pend_check2 --total-steps 4000 --eval-every 4000 --buffer-size 10000 --checkpoint false > /tmp/p.log 2>&1
tail -2 runs/smoke_pend_check2/evals.csv
date
PYTHONPATH=src ~/telos-mjx/bin/python -m telos_sac.train --env humanoid --run-name smoke_hum --num-envs 16 --total-steps 16000 --learning-starts 4000 --chunk-vec-steps 250 --eval-every 16000 --buffer-size 50000 --checkpoint false > /tmp/h.log 2>&1
date
tail -3 /tmp/h.log
cat runs/smoke_hum/evals.csv
cut -d, -f1-6 runs/smoke_hum/progress.csv
