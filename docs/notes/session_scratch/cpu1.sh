cd /mnt/c/Users/Michael/Project-Telos
rm -rf runs/smoke_cpu1env
PYTHONPATH=src timeout 600 ~/telos-mjx/bin/python -m telos_sac.train_cpu_env --run-name smoke_cpu1env --total-steps 20000 --learning-starts 5000 --eval-every 20000 --log-every 5000 --buffer-size 100000 2>&1 | grep -v warp | tail -5
cut -d, -f1-4 runs/smoke_cpu1env/progress.csv
