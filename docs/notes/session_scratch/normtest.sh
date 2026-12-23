cd /mnt/c/Users/Michael/Project-Telos
rm -rf runs/smoke_obsnorm_pend
JAX_PLATFORMS=cpu PYTHONPATH=src timeout 900 ~/telos-mjx/bin/python -m telos_sac.train --env pendulum --run-name smoke_obsnorm_pend --seed 0 --num-envs 4 --total-steps 12000 --learning-starts 500 --chunk-vec-steps 250 --eval-every 4000 --buffer-size 20000 --obs-norm true 2>&1 | grep -v -i warp | tail -4
JAX_PLATFORMS=cpu ~/telos-mjx/bin/python -c "
import pickle,glob; f=sorted(glob.glob('runs/smoke_obsnorm_pend/checkpoints/*.pkl'))[-1]; p=pickle.load(open(f,'rb')); print(f, p['obs_norm'])"
JAX_PLATFORMS=cpu PYTHONPATH=src ~/telos-mjx/bin/python -m pytest -q tests/test_sac_math.py 2>&1 | tail -2
