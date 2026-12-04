"""Havuz belirsizliğinin ikiz kontrolüne etkisi (#15; plan: data/dnn_edgeiiot/README.md, "XAI-3 ikiz kontrolü: havuz
belirsizliğinin etkisi", sonuçlardan ÖNCE yazıldı 04.12.2026). Mac'te çalışır (PCAP'ler ve 29.10 paketi burada).

Uyarı vektörleri: verilen PCAP'ler paketteki modelle değerlendirilir (replay ile aynı çıkarıcı ve karar); içerik taşıyan
(tcp.len > 0) ve kararı ALARM ya da KONTROL olan paketler (XAI-3'ün açıklayacakları). Tekil vektörler (twin_reference.row_hash).
Her beraberlik kuralının referansında (--refs <dir>/<kural>/<AİLE>/twin_ref.npz) her vektör için: birebir eşi var mı, eşin
etiketi, en yakın örneğin etiketi. Uyum = beş referansta cevabın aynı olduğu oran (tekil ve paket ağırlıklı; kaynak başına).
Ölçütler README'de: (1) eşi var/yok ≥ %99, (2) eşin etiketi ≥ %99, (3) en yakın örnek etiketi ≥ %95.
--cf: aynı ölçüm XAI-3'ün karşı-olgu vektörleri için (README "XAI-3 karşı-olgu vektörlerinin ikiz kontrolü"): kaynak
başına en fazla 1.500 tekil uyarı vektörü (tohum 42), karşı-olgu xai_demo_dnn_edgeiiot.Explainer.counterfactual ile;
ölçüt: eşi var / yok cevabı ≥ %99 beş havuzda aynı → twin_sensitivity_cf_<AİLE>.json

  python src/demo/twin_sensitivity_dnn_edgeiiot.py --bundle ~/Desktop/demo/demo_bundle_usage --scenario WEB \\
      --refs ~/Downloads/twin_ref_rules --pcap "$P/Normal_Temperature_and_Humidity.pcap:Normal" ...
  → outputs/dnn_edgeiiot/demo/twin_sensitivity_WEB.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import pandas as pd

import twin_reference_dnn_edgeiiot as tw
from extractor_dnn_edgeiiot import extract, model_matrix, protocol_of
from replay_dnn_edgeiiot import Scenario
from usage_data_dnn_edgeiiot import TIES

CRIT = {"found": 0.99, "label": 0.99, "nearest_label": 0.95}


def alert_vectors(specs, max_packets, scen):
    rows, srcs = [], []
    for spec in specs:
        path, _, label = spec.rpartition(":")
        meta, X = extract(path, max_packets)
        keep = (protocol_of(meta) != "udp").to_numpy()
        X = X[keep].reset_index(drop=True)
        Xc = model_matrix(X, scen.meta["condition"])
        dec = scen.decide(Xc)["decision"].to_numpy()
        m = (X["tcp.len"].to_numpy() > 0) & np.isin(dec, ["ALARM", "KONTROL"])
        rows.append(Xc.to_numpy(np.float32)[m])
        srcs += [os.path.basename(path)] * int(m.sum())
        print(f"  {os.path.basename(path)}: {int(m.sum())} uyarı paketi (içerikli ALARM/KONTROL)")
    return np.concatenate(rows), np.array(srcs)


def agree(df, col, mask=None):
    d = df if mask is None else df[mask]
    if not len(d):
        return None
    same = d.groupby("h")[col].nunique(dropna=False) == 1
    return round(float(same.mean()), 5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", required=True)
    p.add_argument("--scenario", default="WEB")
    p.add_argument("--refs", required=True)
    p.add_argument("--pcap", action="append", required=True)
    p.add_argument("--max-packets", type=int, default=20000)
    p.add_argument("--out", default=None)
    p.add_argument("--cf", action="store_true", help="karşı-olgu vektörleri için ölç")
    p.add_argument("--cf-per-source", type=int, default=1500)
    a = p.parse_args()
    scen = Scenario(os.path.expanduser(a.bundle), a.scenario)
    X, src = alert_vectors(a.pcap, a.max_packets, scen)
    h = tw.row_hash(X)
    uniq, first, n_pk = np.unique(h, return_index=True, return_counts=True)
    if a.cf:
        return cf_sensitivity(a, scen, X, src, uniq, first)
    print(f"Uyarı paketi {len(X)}, tekil vektör {len(uniq)}")
    recs = []
    for tie in TIES:
        ref = tw.load_ref(os.path.join(os.path.expanduser(a.refs), tie, a.scenario))
        if ref is None:
            raise SystemExit(f"Referans yok: {a.refs}/{tie}/{a.scenario}/twin_ref.npz")
        ok, why = tw.check_bundle(ref, {"features": scen.meta["features"], "known_classes": scen.known})
        if list(ref["features"]) != list(scen.meta["features"]) or list(ref["known_classes"]) != list(scen.known):
            raise SystemExit(f"{tie}: referans bu senaryonun modeliyle uyumsuz ({why})")
        for r, hh, s, n in zip(tw.lookup(ref, X[first]), uniq, src[first], n_pk):
            recs.append({"tie": tie, "h": int(hh), "source": s, "n_packets": int(n), "found": r["found"],
                         "label": r.get("label"), "nearest_label": r["nearest_label"],
                         "nearest_distance": r["nearest_distance"]})
    df = pd.DataFrame(recs)
    allfound = df.groupby("h")["found"].all()
    both = df["h"].map(allfound)
    res = {"scenario": a.scenario, "n_alert_packets": int(len(X)), "n_unique_vectors": int(len(uniq)),
           "found_share_by_rule": df.groupby("tie")["found"].mean().round(5).to_dict(),
           "agreement_unique": {"found": agree(df, "found"), "label_if_found_in_all": agree(df, "label", both),
                                "nearest_label": agree(df, "nearest_label")}}
    w = df[df["tie"] == TIES[0]].set_index("h")["n_packets"]
    def agree_w(col, mask=None):
        d = df if mask is None else df[mask]
        same = d.groupby("h")[col].nunique(dropna=False) == 1
        ww = w.reindex(same.index)
        return round(float((same * ww).sum() / ww.sum()), 5) if len(same) else None
    res["agreement_packet_weighted"] = {"found": agree_w("found"), "label_if_found_in_all": agree_w("label", both),
                                        "nearest_label": agree_w("nearest_label")}
    res["by_source"] = {}
    for s_, g in df.groupby("source"):
        res["by_source"][s_] = {"unique": int(g["h"].nunique()), "found": agree(g, "found"),
                                "found_share_value_counts": round(float(g[g["tie"] == TIES[0]]["found"].mean()), 4)}
    u = res["agreement_unique"]
    res["criteria"] = {"1_found": {"value": u["found"], "need": CRIT["found"], "met": u["found"] >= CRIT["found"]},
                       "2_label": {"value": u["label_if_found_in_all"], "need": CRIT["label"],
                                   # beş havuzda da eşi olan vektör yoksa ölçüt TANIMSIZ (None), "sağlandı" sayılmaz
                                   "met": None if u["label_if_found_in_all"] is None
                                   else u["label_if_found_in_all"] >= CRIT["label"]},
                       "3_nearest_label": {"value": u["nearest_label"], "need": CRIT["nearest_label"],
                                           "met": u["nearest_label"] >= CRIT["nearest_label"]}}
    c1, c2 = res["criteria"]["1_found"]["met"], res["criteria"]["2_label"]["met"]
    res["decision"] = ("yaklaşık referans kullanılabilir (1 ve 2 sağlandı)" if c1 and c2 is True else
                       "1 sağlandı, 2 TANIMSIZ (beş havuzda da eşi olan vektör yok): karar kullanıcıda" if c1 and c2 is None
                       else "ölçüt sağlanmadı: ikiz kontrolü eklenmez ya da yeniden eğitim (kullanıcı kararı)")
    out = a.out or f"outputs/dnn_edgeiiot/demo/twin_sensitivity_{a.scenario}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("n_unique_vectors", "found_share_by_rule", "agreement_unique",
                                          "agreement_packet_weighted", "criteria", "decision")}, indent=2, ensure_ascii=False))
    print("Kaynak başına:", json.dumps(res["by_source"], ensure_ascii=False))
    print("Yazıldı:", out)


def cf_sensitivity(a, scen, X, src, uniq, first):
    import time

    from xai_demo_dnn_edgeiiot import Explainer
    rng = np.random.default_rng(42)
    pick = []
    for s_ in sorted(set(src[first])):
        ix = first[src[first] == s_]
        pick += list(rng.choice(ix, a.cf_per_source, replace=False) if len(ix) > a.cf_per_source else ix)
    pick = np.array(sorted(pick))
    exp = Explainer(scen)
    dec = scen.decide(pd.DataFrame(X[pick], columns=scen.meta["features"]))["decision"].to_numpy()
    t0, cfs, info = time.perf_counter(), [], []
    for n, (i, d) in enumerate(zip(pick, dec)):
        c, xc = exp.counterfactual(X[i])
        cfs.append(xc)
        info.append({"source": src[i], "decision": d, "steps": len(c["steps"]), "reached_normal": c["reached_normal"],
                     "changed": bool(c["steps"])})
        if (n + 1) % 250 == 0:
            print(f"  karşı-olgu {n + 1}/{len(pick)} ({time.perf_counter() - t0:.0f} sn)")
    CF = np.stack(cfs)
    rows = []
    for tie in TIES:
        ref = tw.load_ref(os.path.join(os.path.expanduser(a.refs), tie, a.scenario))
        hcf = tw.row_hash(CF)
        pos = np.minimum(np.searchsorted(ref["hash"], hcf), len(ref["hash"]) - 1)
        hit = ref["hash"][pos] == hcf
        for k in range(len(CF)):
            rows.append({"tie": tie, "v": k, "found": bool(hit[k]),
                         "label": str(ref["known_classes"][ref["label"][pos[k]]]) if hit[k] else None,
                         **info[k]})
    df = pd.DataFrame(rows).rename(columns={"v": "h"})
    allf = df["h"].map(df.groupby("h")["found"].all())
    ag = agree(df, "found")
    by_src = {s_: {"n": int(g["h"].nunique()), "found_agreement": agree(g, "found"),
                   "reached_normal": round(float(g[g["tie"] == TIES[0]]["reached_normal"].mean()), 4)}
              for s_, g in df.groupby("source")}
    d0 = df[df["tie"] == TIES[0]]
    res = {"scenario": a.scenario, "n_cf_vectors": int(len(CF)), "per_source_cap": a.cf_per_source,
           "reached_normal": round(float(d0["reached_normal"].mean()), 4),
           "mean_steps": round(float(d0["steps"].mean()), 3), "unchanged": int((~d0["changed"]).sum()),
           "found_share_by_rule": df.groupby("tie")["found"].mean().round(5).to_dict(),
           "agreement_found": ag, "label_agreement_if_found_in_all": agree(df, "label", allf),
           "n_found_in_all": int(df[allf]["h"].nunique()), "by_source": by_src,
           "criterion": {"value": ag, "need": 0.99, "met": ag >= 0.99},
           "decision": ("karşı-olgu için de k/5 gösterimi (replay --twin-cf)" if ag >= 0.99
                        else "karşı-olgunun ikiz kontrolü kartta GÖSTERİLMEZ")}
    out = a.out or f"outputs/dnn_edgeiiot/demo/twin_sensitivity_cf_{a.scenario}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("Yazıldı:", out, f"({time.perf_counter() - t0:.0f} sn)")


if __name__ == "__main__":
    main()
