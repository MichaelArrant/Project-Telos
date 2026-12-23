cd /mnt/c/Users/Michael/Project-Telos
PYTHONPATH=src ~/telos-mjx/bin/python -m telos_sac.train --env pendulum --run-name smoke_pend_check --total-steps 2000 --eval-every 2000 --buffer-size 10000 --checkpoint false 2>&1 | grep -E "eval|finished"
grep xla runs/smoke_pend_check/config.json
