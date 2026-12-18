"""Summarize the recorded SwiftFL study. Python 3.10+, standard library."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
from math import ceil, isclose
import hashlib
import json

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1] / "exp/traffic/study/femnist"
SEEDS = (12345, 12346, 12347)
METHODS = ("fifo", "strict", "fixed", "adaptive", "fedavg")
EXTRA = ("fixed05", "adaptive_1_3", "adaptive_3_10", "adaptive_5_15")
files = {}


def read(method, seed, profile="X", mbps=30):
    label = f"{method}_{profile}_{mbps}mbps_s{seed}_r50"
    path = ROOT / label / "traffic_metrics.json"
    raw = path.read_bytes()
    d = json.loads(raw)
    assert d["seed"] == seed and d["completed_rounds"] == 50
    assert d["profile"] == profile and d["shared_mbps"] == mbps
    assert d["target_val_acc"] == .7 and d["chunk_bytes"] == 16384
    assert [r["completed_rounds"] for r in d["evaluations"]] == list(range(10, 51, 10))
    assert d["tta_s"] == next((e["time_s"] for e in d["evaluations"] if e["val_acc"] >= .7), None)
    assert len(d["slow_clients"]) == (20 if profile == "X" else 0)
    fedavg = method == "fedavg"
    assert d["spec_jobs_executed"] == d["spec_unique_updates_applied"] == (0 if fedavg else 126)
    assert len(d["updates"]) == len({u["payload_id"] for u in d["updates"]}) == (500 if fedavg else 626)
    assert sum(u["bytes"] for u in d["updates"]) == d["bytes"]["access"] == d["bytes"]["normal"] + d["bytes"]["spec"]
    groups = defaultdict(list)
    for u in d["updates"]:
        groups[u["version"], u["kind"]].append(u)
        assert isclose(u["received_s"] - u["ready_s"], u["latency_s"], abs_tol=1e-8)
    for i, r in enumerate(d["rounds"]):
        assert r["round"] == i and r["normal_required"] == 10
        assert r["spec_required"] == (3 if i >= 8 and not fedavg else None)
        for kind, ids in (("normal", "normal_clients"), ("spec", "applied_spec_clients")):
            group = groups[i, kind]
            assert sorted(u["client"] for u in group) == r[ids]
            assert len(set(r[ids])) == (r[kind + "_required"] or 0)
            assert r[kind + "_ready_s"] == max((u["received_s"] for u in group), default=None)
        assert r["aggregate_s"] == max(r["normal_ready_s"], r["spec_ready_s"] or 0.)
    assert d["simulation_s"] == d["rounds"][-1]["aggregate_s"]
    files[label] = hashlib.sha256(raw).hexdigest()
    return d


def index(d):
    return {(u["version"], u["client"], u["kind"]): u for u in d["updates"]}


def check_pair(f, d):
    assert f["slow_clients"] == d["slow_clients"]
    assert all(a["normal_clients"] == b["normal_clients"] for a, b in zip(f["rounds"], d["rounds"]))
    if d["method"].lower() == "fedavg":
        return
    u, v = index(f), index(d)
    assert u.keys() == v.keys()
    assert all(x["bytes"] == v[k]["bytes"] and abs(x["ready_s"]-v[k]["ready_s"]) < 1e-9 for k,x in u.items())
    assert all(abs(a["aggregate_s"]-b["aggregate_s"]) < 1e-9 for a,b in zip(f["rounds"],d["rounds"]))


def stats(d):
    s = d["spec_active"]
    rows = d["rounds"][8:]
    if d["method"].lower() != "fedavg":
        assert s["rounds"] == list(range(8, 50))
        assert s["normal_chunk_count"] == sum(ceil(u["bytes"]/16384) for u in d["updates"]
                                             if u["version"] >= 8 and u["kind"] == "normal")
        for kind in ("normal", "spec"):
            lat = [u["latency_s"] for u in d["updates"] if u["kind"] == kind and u["version"] >= 8]
            assert isclose(mean(lat), s["update_latency"][kind]["mean_s"])
    return dict(seed=d["seed"], nmean=s["normal_chunk_queue_mean_s"], p95=s["normal_chunk_queue_p95_s"],
                normal=s["update_latency"]["normal"]["mean_s"], spec=s["update_latency"]["spec"]["mean_s"],
                n_chunks=s["normal_chunk_count"], all_p95=d["normal_chunk_queue_p95_s"],
                all_n=d["update_latency"]["normal"]["mean_s"], sim=d["simulation_s"],
                val_pct=100*d["evaluations"][-1]["val_acc"], test_pct=100*d["final_test_acc"],
                tta=d["tta_s"], wall=d["experiment_wall_s"], floor=d["min_rho_fraction_when_contested"],
                applied=d["spec_unique_updates_applied"], byte_counts=d["bytes"],
                last_spec=sum((r["spec_ready_s"] or 0)>r["normal_ready_s"] for r in rows),
                start_r9=d["rounds"][7]["aggregate_s"],
                r9=[None if rows[0][key] is None else rows[0][key] - d["rounds"][7]["aggregate_s"]
                    for key in ("normal_ready_s", "spec_ready_s", "aggregate_s")],
                validation=[[r["time_s"],100*r["val_acc"]] for r in d["evaluations"]])


def subgroup(pairs):
    diffs = [a-f for f,a in pairs]
    return dict(n=len(pairs), fifo=mean(x[0] for x in pairs), adaptive=mean(x[1] for x in pairs),
                mean_change=mean(diffs), faster=sum(x < -1e-6 for x in diffs),
                slower=sum(x > 1e-6 for x in diffs), changes=sorted(round(x, 6) for x in diffs))


def main():
    runs = {name: [read(name, s) for s in SEEDS] for name in METHODS}
    controls = {name:read(name, SEEDS[0]) for name in EXTRA}
    for d in controls.values():
        check_pair(runs["fifo"][0], d)
    assert index(controls["fixed05"]) == index(runs["adaptive"][0])
    dynamic = read("adaptive", SEEDS[0], "D", 100)
    strata, comparisons = defaultdict(list), []
    for j, f in enumerate(runs["fifo"]):
        for group in runs.values():
            check_pair(f, group[j])
        a = runs["adaptive"][j]
        faster = sum(r["normal_ready_s"] < t["normal_ready_s"] - 1e-6
                     for r, t in zip(a["rounds"][8:], f["rounds"][8:]))
        slower = sum(r["normal_ready_s"] > t["normal_ready_s"] + 1e-6
                     for r, t in zip(a["rounds"][8:], f["rounds"][8:]))
        v, by_rate = index(a), defaultdict(list)
        for key,u in index(f).items():
            if u["version"] < 8 or u["kind"] != "normal":
                continue
            rate = "5" if u["client"] in f["slow_clients"] else "100"
            pair = (u["latency_s"],v[key]["latency_s"])
            by_rate[rate].append(pair)
            strata[rate].append(pair)
        comparisons.append(dict(seed=SEEDS[j], faster=faster, slower=slower,
            by_rate={k:{m:y for m,y in subgroup(p).items() if m != "changes"} for k,p in by_rate.items()}))
    paired = {m:list(map(stats,g)) for m,g in runs.items()}
    averages = {m:{k:mean(r[k] for r in g) for k in g[0] if all(isinstance(r[k], (float,int))
                 for r in g) and k != "seed"} for m,g in paired.items()}
    start,end = dynamic["drop_window_s"]
    ds = dynamic["drop_normal_delay_samples"]
    trace = dict(window=[start,end], samples=[[round(t,2), None if v is None else round(v,6)] for t,v in ds],
                 history=[[round(t,2),round(100*v,3)] for t,v in dynamic["rho_history"] if t<=ds[-1][0]])
    result = dict(paired=paired, means=averages, by_seed=comparisons,
                  pooled={k:subgroup(p) for k,p in strata.items()},
                  sensitivity={m:stats(d) for m,d in controls.items()}, dynamic=stats(dynamic),
                  trace=trace, sha256=files)
    (BASE/"measurements.json").write_text(json.dumps(result,separators=(",",":"))+"\n",encoding="utf-8")
    print("Checked",len(files),"runs.")
    for k, group in result["pooled"].items():
        print(k, {name:n for name,n in group.items() if name != "changes"})
    for m,row in averages.items():
        print(m,[round(row[k],5) for k in ("all_p95","all_n","sim","val_pct","test_pct","wall")])
    for k in ("nmean","p95","normal","spec"):
        print(k,100*(averages["adaptive"][k]/averages["fifo"][k]-1))


if __name__ == "__main__":
    main()
