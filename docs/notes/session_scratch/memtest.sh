cd /mnt/c/Users/Michael/Project-Telos
PYTHONPATH=src timeout 1200 ~/telos-mjx/bin/python -m telos_sac.train --env humanoid --run-name smoke_burst_mem --seed 0 --num-envs 32 --utd 1.0 \
  --total-steps 24000 --learning-starts 10000 --buffer-size 1000000 --chunk-vec-steps 248 --eval-every 1000000 \
  --collect-per-update 8 > /tmp/memtest.out 2> /tmp/memtest.err; echo "exit=$?"
grep -i "RESOURCE\|rematerial" /tmp/memtest.err | head -3; tail -2 /tmp/memtest.out
nvidia-smi --query-gpu=memory.used --format=csv,noheader
