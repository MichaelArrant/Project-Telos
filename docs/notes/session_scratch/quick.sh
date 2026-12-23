cd /mnt/c/Users/Michael/Project-Telos
rm -rf runs/smoke_pend_donate
PYTHONPATH=src ~/telos-mjx/bin/python -m telos_sac.train --env pendulum --run-name smoke_pend_donate --total-steps 4000 --eval-every 4000 --buffer-size 10000 --checkpoint false > /tmp/q.log 2>&1
tail -2 /tmp/q.log; tail -1 runs/smoke_pend_donate/evals.csv | cut -d, -f1-4
