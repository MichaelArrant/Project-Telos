"""Independently verify the saved Phase 5 episode data and key frozen-protocol verdicts.
No simulations or training are run. Python standard library only.
Run from any location: python experiments/phase5/audit_saved_results.py
"""
from pathlib import Path
from itertools import combinations
from fractions import Fraction
import csv, json, math
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/phase5"
FAMILY = ("ideal", "wide", "wide+ideal")
NAMES = [f"{f}_s{i}" for f in FAMILY for i in range(5)]
EV = {f: ([0,1,2,3,4] if f == "wide" else [0,2,3,4]) for f in FAMILY}
JUDGED = [f"{f}_s{i}" for f in FAMILY for i in EV[f]]
GROUPS = ("abdomen", "hips", "knees", "arms")
INVALID = {f"{g}_T100_winf_{m}kg" for g in ("peak","walking") for m in (20,40)}
def read(p): return json.loads(p.read_text(encoding="utf-8"))
def validate_metrics(m, n, k, label):
    for key, a in m.items():
        assert len(a) == n and all(len(row)==k for row in a), (label,key,"shape")
        assert all(math.isfinite(x) for row in a for x in row), (label,key,"nonfinite")
    assert all(x in (0,1) for row in m["survived"] for x in row), label
    assert all(1<=x<=1000 for row in m["steps"] for x in row), label
    assert all(not x or step==1000 for r,t in zip(m["survived"],m["steps"]) for x,step in zip(r,t)),label
def success(m,i,bar=1.0):
    return Fraction(100*sum(bool(s) and v>=bar for s,v in zip(m["survived"][i],m["speed"][i])),len(m["speed"][i]))
def mean(a): return sum(a)/len(a)
def load_study(study,names,starts,exclude=()):
    out={}; skipped={}
    for p in sorted((BASE/study).glob("*.json")):
        if p.stem in ("summary","selected","wide_own_worst"): continue
        d=read(p); assert d["policies"]==names and d["start_states"]==starts,(study,p.name,"seed mismatch")
        validate_metrics(d["metrics"],len(names),len(starts),p.name)
        (skipped if p.stem in exclude else out)[p.stem]=d["metrics"]
    return out,skipped
def s(d,c,f,i,bar=1.0): return success(d[c],NAMES.index(f"{f}_s{i}"),bar)
def confirm_csv(study,d,baseline):
    rows=list(csv.DictReader((BASE/study/"summary.csv").open(newline="")))
    assert len(rows)==len(d)*3 and {(r["condition"],r["family"]) for r in rows}=={(c,f) for c in d for f in FAMILY}
    for r in rows:
        c,f=r["condition"],r["family"]
        def vector(bar): return [s(d,c,f,i,bar) for i in range(5)]
        a=vector(1.0); alt=vector(.75)
        def label(bar,vals):
            losses=[s(d,baseline,f,i,bar)-vals[i] for i in EV[f]]
            return "robust" if sum(x<=10 for x in losses)>=4 else "not robust" if sum(x>=20 for x in losses)>=4 else "inconclusive"
        for i in range(5):
            assert abs(float(r[f"success_s{i}"])-float(a[i]))<.0001,(study,c,f,i)
            surv=100*mean(d[c]["survived"][NAMES.index(f"{f}_s{i}")])
            assert abs(float(r[f"survival_s{i}"])-surv)<.0001
        for col,vec in (("success_mean_evaluable",a),("success075_mean_evaluable",alt)):
            assert abs(float(r[col])-float(mean([vec[i] for i in EV[f]])))<.0001,(study,c,f,col)
        assert r["label"]==label(1.0,a) and r["label_075"]==label(.75,alt),(study,c,f,"label")
    print(f"{study}: {len(d)} valid conditions, {len(rows)} CSV rows match raw walking success, survival, both speed criteria and labels")
def floatlist(a): return [float(x) for x in a]
def main():
    starts=list(range(6000,6050))
    protocol=(ROOT/"docs/phase5/PROTOCOL.md").read_text(encoding="utf-8")
    frozen=[int(x) for x in protocol.split("**Set F (5C, once):**")[1].split("```")[1].split()]
    reserve=[int(x) for x in protocol.split("**Set R (only if retraining is approved, once):**")[1].split("```")[1].split()]
    assert len(set(frozen))==len(frozen)==100 and len(set(reserve))==len(reserve)==100
    assert not set(frozen)&(set(starts)|set(reserve)|set(range(3000,3100)))
    a,_=load_study("5a",NAMES,starts)
    b,bad=load_study("5b",NAMES,starts,INVALID)
    c,_=load_study("5c",NAMES,frozen)
    t,_=load_study("timestep_check",JUDGED,list(range(3000,3100)))
    assert (len(a),len(b),len(bad),len(c),len(t))==(73,80,4,12,16)
    assert set(bad)==INVALID
    assert all(not any(row) for m in bad.values() for row in m["survived"])
    for k,d in (("5a",a),("5b",b),("5c",c)):
        confirm_csv(k,d,"rotary_T100_winf" if k=="5b" else "ideal")
    print("Invalid 5B cells: 3,000 episodes preserved and excluded; corrected versions included.")
    # 5A Shapley computed independently by averaging each marginal loss over permutations.
    from itertools import permutations
    for i in EV["ideal"]:
        shares={g:Fraction(0) for g in GROUPS}
        for order in permutations(GROUPS):
            prev="ideal"; cur=[]
            for g in order:
                cur.append(g); name=("all" if len(cur)==4 else "+".join(x for x in GROUPS if x in cur))+"@10Hz"
                shares[g]+=s(a,prev,"ideal",i)-s(a,name,"ideal",i); prev=name
        shares={g:v/24 for g,v in shares.items()}
        assert max(shares,key=shares.get)=="hips"
        official=read(BASE/"5a/summary.json")["results"]["shapley 10 Hz, bar 1.0"]["points_by_group"]
        for g,v in shares.items(): assert abs(float(v)-official[g][f"ideal_s{i}"])<=0.00501
        print("H1 seed",i,"Shapley", {g:round(float(v),2) for g,v in shares.items()})
    sel=read(BASE/"5c/selected.json")
    for hz in (10,6):
        expected=min(GROUPS,key=lambda g:mean([success(a[f"{g}@{hz}Hz"],NAMES.index(p)) for p in JUDGED]))
        assert sel[f"single_{hz}hz"]==expected
        for i in range(5):
            assert sel["wide_own_worst_group"][str(hz)][str(i)]==min(GROUPS,key=lambda g:s(a,f"{g}@{hz}Hz","wide",i))
    pairs=["+".join(x) for x in combinations(GROUPS,2)]
    assert sel["pair_10hz"]==min(pairs,key=lambda g:mean([success(a[f"{g}@10Hz"],NAMES.index(p)) for p in JUDGED]))
    print("5C selection matches 5A rule; Set F and reserved Set R disjoint.")
    extra=read(BASE/"5c/wide_own_worst.json")
    assert extra["start_states"]==frozen and len(extra["episodes"])==6
    for key,m in extra["episodes"].items(): validate_metrics(m,1,100,key)
    def local_worst(i,hz,bar):
        cond=sel["wide_own_worst_group"][str(hz)][str(i)]+f"@{hz}Hz"
        return s(c,cond,"wide",i,bar) if cond in c else success(extra["episodes"][f"wide_s{i} {cond}"],0,bar)
    report=read(BASE/"5c/summary.json")["results"]
    for bar in (1.0,.75):
        r=report[f"bar {bar:.2g} m/s"] if f"bar {bar:.2g} m/s" in report else report[f"bar {bar} m/s"]
        for hz in (10,6):
            drops=[s(c,f"all@{hz}Hz","wide",i,bar)-local_worst(i,hz,bar) for i in range(5)]
            h=r[f"H2 at {hz} Hz"+(" (secondary)" if hz==6 else "")]
            assert floatlist([-x for x in drops])==[round(x,8) for x in h["alone minus all"]]
            v="supported" if sum(x>=20 for x in drops)>=4 else "not supported" if sum(x<=-20 for x in drops)>=4 else "inconclusive"
            assert v==h["verdict"]
            print(f"H2 {hz}Hz bar {bar}: {floatlist(drops)}, {v}")
        lp=[s(c,"rotary_T100_w25","ideal",i,bar)-s(c,"peak_T100_w25","ideal",i,bar) for i in EV["ideal"]]
        lw=[s(c,"rotary_T100_w25","ideal",i,bar)-s(c,"walking_T100_w25","ideal",i,bar) for i in EV["ideal"]]
        v="supported" if all(x>=20 for x in lp) and all(x<10 for x in lw) else "not supported" if all(x<10 for x in lp) or all(x>=20 for x in lw) else "inconclusive"
        assert v==r["H3"]["verdict"]; print(f"H3 bar {bar}: peak {floatlist(lp)}, walking {floatlist(lw)}, {v}")
        vv=[]
        for g in ("rotary","peak","walking"):
            name=f"{g}_T100_w25_mixed"
            ds=[s(c,name,"wide",i,bar)-s(c,name,"ideal",i,bar) for i in EV["ideal"]]
            v="supported" if all(x>0 for x in ds) and mean(ds)>=20 else "not supported" if all(x<0 for x in ds) and mean(ds)<=-20 else "inconclusive"
            vv.append(v); assert v==r["H4"]["systems"][name]["verdict"]
            assert abs(float(mean(ds))-r["H4"]["systems"][name]["mean"])<1e-8
            print(f"H4 {g} bar {bar}: {floatlist(ds)}, mean {float(mean(ds))}")
        v="supported" if vv.count("supported")>=2 else "not supported" if vv.count("not supported")>=2 else "inconclusive"
        assert v==r["H4"]["verdict"]
        print("H4 verdict:",v)
        for k,x in r["retraining trigger"].items():
            vals=[s(c,"ideal","wide",i,bar)-(local_worst(i,int(k.split()[-2]),bar) if k.startswith("own worst group ") else s(c,k,"wide",i,bar)) for i in range(5)]
            assert floatlist(vals)==[round(y,8) for y in x["points lost by seed"]] and (sum(y>=20 for y in vals)>=4)==x["met"]
        print("Retraining trigger:",[k for k,x in r["retraining trigger"].items() if x["met"]])
    # Independent point estimate of paired differences in time-step degradation.
    ts=list(csv.DictReader((BASE/"timestep_check/summary.csv").open(newline="")))
    for row in ts:
        m=t[row["condition"]+"__"+row["step"]]
        ids=range(13) if row["family"]=="all" else [i for i,p in enumerate(JUDGED) if p.rsplit("_s",1)[0]==row["family"]]
        p=mean([success(m,i) for i in ids])
        assert abs(float(p)-float(row["walking_success"]))<=.00501
    d0=mean([success(t["ideal__3ms"],i) for i in range(13)])
    d1=mean([success(t["ideal__0.3ms"],i) for i in range(13)])
    for condition in [k.removesuffix("__3ms") for k in t if k.endswith("__3ms") and not k.startswith("ideal__")]:
        diff=d1-mean([success(t[condition+"__0.3ms"],i) for i in range(13)])-(d0-mean([success(t[condition+"__3ms"],i) for i in range(13)]))
        assert abs(diff)<=5;print("Timestep:",condition,round(float(diff),2),"pp")
    print("Verified 157,150 saved episode records (including 3,000 invalid, excluded). PASS")
if __name__=="__main__": main()
