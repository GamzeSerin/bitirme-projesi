"""Analist yükü: bağlantı ve olay (incident) düzeyi yan yana (README "olay (incident) düzeyi ve analist yükü", plan
04.12.2026). Veritabanındaki bir oynatmadan (Mac). Tanımlayıcı; başarı eşiği yok.

Raporlanan: rol (normal / yeni cihaz / bilinen / görülmemiş) başına analiste giden bağlantı ve olay sayısı, sıkıştırma oranı;
W = 10 / 60 / 300 sn duyarlılığı; olay kategorisinin (sistemin gördüğüyle: saldırı izi olan / olmayan)
gerçek rolle uyumu (saldırı izi olan olaylarda bilinen / görülmemiş ayrımı sistemce yapılamaz; ikisinin karışması
açıkça raporlanır); yalnız engellenen (bilinen, otomatik durduruldu) olaylar ayrıca.

  python src/demo/incident_load_dnn_edgeiiot.py --run 3   → outputs/dnn_edgeiiot/demo/incident_load_run3.json

"Cihazı tanıt" etkisi (TODO D; README plan 09.12.2026). Veritabanına yazmaz, kararlara dokunmaz:
  python src/demo/incident_load_dnn_edgeiiot.py --run 3 --teach-first   → .../teach_first_run3.json
"""
import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "web"), os.path.dirname(HERE)]

import db_dnn_edgeiiot as dbm  # noqa: E402
import timeline_dnn_edgeiiot as tlm  # noqa: E402

ROLES = ["normal", "newdev", "known", "unseen"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--db", default=None)
    p.add_argument("--windows", default="10,60,300")
    p.add_argument("--out", default=None)
    p.add_argument("--teach-first", action="store_true", help="ilk 'profilde olmayan cihaz' olayında cihazı tanıt (W=60)")
    a = p.parse_args()
    db = dbm.DB(dbm.database_url(a.db))
    if a.teach_first:
        return teach_first(db, a)
    res = {"run": a.run, "windows": {}}
    for W in [float(w) for w in a.windows.split(",")]:
        tl = tlm.timeline(db, a.run, incident_window=W)
        br = tl["by_role"]
        inc = tl["incidents"]
        an = [i for i in inc if i["kind"] != "known_blocked"]
        rows = {}
        for r in ROLES:
            nc = br.get(r, {}).get("to_analyst", 0)
            ni = sum(i["role"] == r for i in an)
            rows[r] = {"analyst_connections": nc, "analyst_incidents": ni,
                       "compression": round(nc / ni, 2) if ni else None,
                       "known_blocked_incidents": sum(i["role"] == r and i["kind"] == "known_blocked" for i in inc),
                       "blocked_connections": br.get(r, {}).get("blocked", 0)}
        tot_c = sum(v["analyst_connections"] for v in rows.values())
        tot_i = len(an)
        cat = Counter((i["kind"], i["role"]) for i in an)
        attack_roles = {"known", "unseen"}
        at = [i for i in an if i["kind"] == "attack_trace"]
        uf = [i for i in an if i["kind"] == "unfamiliar"]
        res["windows"][str(int(W))] = {
            "by_role": rows, "total": {"analyst_connections": tot_c, "analyst_incidents": tot_i,
                                       "compression": round(tot_c / tot_i, 2) if tot_i else None,
                                       "connections_all": tl["series"]["counts"]["connections"][-1]},
            "load_share": {"per_connection": round(tot_c / max(1, tl["series"]["counts"]["connections"][-1]), 4)},
            "category_vs_role": {f"{k}|{r}": n for (k, r), n in sorted(cat.items())},
            "category_agreement": {
                "attack_trace_from_attack_source": round(sum(i["role"] in attack_roles for i in at) / len(at), 4) if at else None,
                # bilinen ve görülmemiş saldırı sistemin gözünden ayrılamaz: ikisi de attack_trace; karışma açıkça
                "attack_trace_by_true_role": dict(Counter(i["role"] for i in at)),
                "attack_trace_connections_by_true_role": {r: sum(i["n_connections"] for i in at if i["role"] == r)
                                                          for r in ROLES},
                "unfamiliar_from_normal_or_newdev": round(sum(i["role"] in ("normal", "newdev") for i in uf) / len(uf), 4) if uf else None,
                "unfamiliar_by_true_role": dict(Counter(i["role"] for i in uf)),
                "n_attack_trace": len(at), "n_unfamiliar": len(uf)}}
        w = res["windows"][str(int(W))]
        print(f"\nW = {int(W)} sn")
        print(f"  {'rol':8s} {'analiste bağlantı':>18s} {'analiste olay':>14s} {'sıkıştırma':>11s} {'engellenen olay':>16s}")
        for r in ROLES:
            v = rows[r]
            print(f"  {r:8s} {v['analyst_connections']:>18,} {v['analyst_incidents']:>14,} {str(v['compression']):>11s} "
                  f"{v['known_blocked_incidents']:>16,}")
        print(f"  {'toplam':8s} {tot_c:>18,} {tot_i:>14,} {str(w['total']['compression']):>11s}")
        print("  kategori × gerçek rol:", w["category_vs_role"])
        print("  uyum:", w["category_agreement"])
    out = a.out or f"outputs/dnn_edgeiiot/demo/incident_load_run{a.run}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print("\nYazıldı:", out)


def teach_first(db, a):
    """README "Cihazı tanıt profili günceller" ölçümü: önce/sonra, gerçek rol ve kapanan saldırı izi olan olay."""
    before = tlm.timeline(db, a.run, incident_window=60.0, taught=[])["incidents"]
    nd = sorted([i for i in before if i.get("subkind") == "new_device"], key=lambda i: i["t"])
    if not nd:
        print("profilde olmayan cihaz olayı yok")
        return
    f = nd[0]
    taught = [{"server": f["server"], "port": f["port"], "t_added": f["t"], "incident_id": f["id"]}]
    after = tlm.timeline(db, a.run, incident_window=60.0, taught=taught)["incidents"]
    an = lambda L, r: sum(i["role"] == r and i["kind"] in ("attack_trace", "unfamiliar") for i in L)
    closed = [i for i in after if i["kind"] == "profiled"]
    nd_keys = Counter((i["server"], i["port"]) for i in nd)
    res = {"run": a.run, "window": 60, "taught": taught[0],
           "newdev_incidents_by_service": {f"{s}:{p}": n for (s, p), n in nd_keys.most_common()},
           "analyst_incidents_before": {r: an(before, r) for r in ROLES},
           "analyst_incidents_after": {r: an(after, r) for r in ROLES},
           "auto_closed": len(closed), "auto_closed_by_true_role": dict(Counter(i["role"] for i in closed)),
           "auto_closed_attack_trace": sum(i["kind"] == "attack_trace" for i in closed),
           "criteria": {}}
    ba, aa = res["analyst_incidents_before"], res["analyst_incidents_after"]
    res["criteria"] = {"a_newdev_only_taught_left": aa["newdev"] == 1,
                       "b_closed_all_newdev": bool(closed) and all(i["role"] == "newdev" for i in closed),
                       "c_no_attack_closed": res["auto_closed_attack_trace"] == 0
                       and aa["known"] == ba["known"] and aa["unseen"] == ba["unseen"]}
    out = a.out or os.path.join("outputs", "dnn_edgeiiot", "demo", f"teach_first_run{a.run}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("yazıldı:", out)


if __name__ == "__main__":
    main()
