cd /mnt/c/Users/Michael/Project-Telos
rm -rf runs/smoke_ckpt_a runs/smoke_ckpt_b
export JAX_PLATFORMS=cpu PYTHONPATH=src
~/telos-mjx/bin/python -m telos_sac.train --env pendulum --run-name smoke_ckpt_a --seed 0 --num-envs 4 --total-steps 6000 --learning-starts 500 --chunk-vec-steps 250 --eval-every 2000 --buffer-size 20000 2>&1 | grep "steps  eval" | tail -3
~/telos-mjx/bin/python -m telos_sac.train --env pendulum --run-name smoke_ckpt_b --seed 0 --num-envs 4 --total-steps 6000 --learning-starts 500 --chunk-vec-steps 250 --eval-every 6000 --ckpt-every 2000 --obs-norm true 2>&1 | grep "steps  eval" | tail -3
ls runs/smoke_ckpt_a/checkpoints runs/smoke_ckpt_b/checkpoints; wc -l runs/smoke_ckpt_a/evals.csv runs/smoke_ckpt_b/evals.csv
~/telos-mjx/bin/python -c "
import pickle; a=pickle.load(open('runs/smoke_ckpt_a/checkpoints/actor_6000.pkl','rb')); print('a keys', sorted(a))
b=pickle.load(open('runs/smoke_ckpt_b/checkpoints/actor_6000.pkl','rb')); print('b keys', sorted(b))"
