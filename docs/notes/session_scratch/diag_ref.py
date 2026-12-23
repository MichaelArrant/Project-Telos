import sys, numpy as np
sys.path.insert(0, "/mnt/c/Users/Michael/Project-Telos/src"); sys.path.insert(0, "/mnt/c/Users/Michael/Project-Telos/tests/reference")
import jax.numpy as jnp
import telos_sac.distributions as D
mode = sys.argv[1]
if mode == "sb3eps":   # emulate SB3's log(1 - a^2 + 1e-6)
    D.tanh_log_det_jacobian = lambda u: jnp.sum(jnp.log(1 - jnp.tanh(u) ** 2 + 1e-6), axis=-1)
import make_case
make_case.OUT = make_case.HERE / ("out_" + mode); make_case.OUT.mkdir(exist_ok=True)
# reuse the same case: copy case.npz then run only our side
import shutil; shutil.copy(make_case.HERE / "out/case.npz", make_case.OUT / "case.npz")
case = np.load(make_case.OUT / "case.npz")
orig_save = np.savez
def savez(path, **kw):
    if str(path).endswith("case.npz"): return
    orig_save(path, **kw)
make_case.np.savez = savez
make_case.main()
ours = np.load(make_case.OUT / "ours.npz"); sb3 = np.load(make_case.HERE / "out/sb3.npz")
def rel(k): a=ours[k].astype(np.float64); b=sb3[k].astype(np.float64); return np.max(np.abs(a-b))/max(np.max(np.abs(b)),1e-12)
for k in ["grad.target_y","grad.actor.trunk.0.W","grad.actor.mu.W","grad.actor.log_std.b","u0.actor_loss","final.actor.trunk.1.W"]:
    print(f"{mode:7s} {k:24s} {rel(k):.2e}")
# where are the big final-param diffs? relate to |grad|
k="actor.trunk.1.W"; d=np.abs(ours["final."+k]-sb3["final."+k]); g=np.abs(sb3["grad."+k])
i=np.argsort(d.ravel())[-5:]
print("largest final diffs:", d.ravel()[i], " |grad| there:", g.ravel()[i], " median |grad|:", np.median(g))
print("fraction of elements with final diff > 1e-6:", (d>1e-6).mean())
