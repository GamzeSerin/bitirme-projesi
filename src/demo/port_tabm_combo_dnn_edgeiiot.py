"""Kapı oltası + TabM birleşimi (Run 3). Analiz planı README'de, bu koddan ÖNCE yazıldı
("Kapı oltası + TabM birleşimi (Run 3). Analiz planı", 09.12.2026). Veritabanındaki oynatmadan (Mac); veritabanına yazmaz.

Birim = bağlantı, (kaynak, bağlantı anahtarı) başına bir kez (arayüzün üç göstergesiyle aynı sayım; timeline'daki gc).
TabM yakaladı = engellendi (SALDIRI paketi) VEYA analiste (içerikli ALARM/KONTROL). Olta yakaladı = hizmeti (sunucu IP,
kapı; port kuralı) profilde yok. Profiller: R1 = oynatmanın 1. sahnesindeki hizmetler (demodaki profil); R2 = tam veri P1
(--full-profile ile Kaggle'ın port_profile.json'u). Her biri + C80 (tcp 192.168.0.128:80 profilde).

  python src/demo/port_tabm_combo_dnn_edgeiiot.py --run 3
  python src/demo/port_tabm_combo_dnn_edgeiiot.py --run 3 --full-profile outputs/dnn_edgeiiot/port_profile/port_profile.json
  → outputs/dnn_edgeiiot/port_profile/combo_run3.json ve combo_run3.md
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "web"), os.path.dirname(HERE)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import db_dnn_edgeiiot as dbm  # noqa: E402
import timeline_dnn_edgeiiot as tlm  # noqa: E402

ROLES = ["normal", "newdev", "known", "unseen"]
ROLE_TR = {"normal": "Normal cihazlar", "newdev": "Yeni cihaz (Modbus)", "known": "Bilinen saldırı", "unseen": "Görülmemiş saldırı"}
C80 = ("192.168.0.128", 80)


def frames(db, run_id, window=30.0, newdev="modbus"):
    """timeline()'daki gc ile aynı: (kaynak, bağlantı) başına TabM sonucu ve 1. sahnede görülme; uç noktalarla."""
    src = tlm.roles(tlm._df(db, "SELECT id, pcap, label, family, kind, n_packets FROM sources WHERE run_id = ?", (run_id,),
                            ["id", "pcap", "label", "family", "kind", "n_packets"]), newdev)
    pk = tlm._df(db, "SELECT source_id, t_rel, decision, tcp_len, conn_key FROM packets WHERE run_id = ?", (run_id,),
                 ["source_id", "t_rel", "decision", "tcp_len", "conn_key"])
    conn = tlm._df(db, "SELECT source_id, conn_key, end_a, end_b FROM connections WHERE run_id = ?", (run_id,),
                   ["source_id", "conn_key", "end_a", "end_b"])
    pk = tlm._place(pk, src, window)
    pk["_unk"] = (pk["tcp_len"] > 0) & pk["decision"].isin(["ALARM", "KONTROL"])
    pk["_sal"] = pk["decision"] == "SALDIRI"
    pk["_s0"] = pk["scene"] == 0
    gc = pk.groupby(["source_id", "conn_key"]).agg(unk=("_unk", "any"), sal=("_sal", "any"),
                                                   scene0=("_s0", "any")).reset_index()
    gc["role"] = gc["source_id"].map(dict(zip(src["id"], src["role"])))
    gc = gc.merge(conn, on=["source_id", "conn_key"], how="left")
    sides = [tlm.service_sides(a, b) if isinstance(a, str) and isinstance(b, str) else (None, None, None)
             for a, b in zip(gc["end_a"], gc["end_b"])]
    gc["server"], gc["port"] = [x[1] for x in sides], [x[2] for x in sides]
    gc["has_port"] = gc["port"].notna()
    gc["tabm"] = gc["unk"] | gc["sal"]
    return gc


def table(gc, prof):
    key = list(zip(gc["server"], gc["port"].map(lambda p: None if pd.isna(p) else int(p))))
    olta = gc["has_port"].to_numpy() & np.array([k not in prof for k in key])
    tabm = gc["tabm"].to_numpy()
    out = {}
    for r in ROLES:
        m = (gc["role"] == r).to_numpy()
        n = int(m.sum())
        c = lambda x: int((x & m).sum())
        out[r] = {"connections": n, "no_port": int((m & ~gc["has_port"].to_numpy()).sum()),
                  "tabm": c(tabm), "olta": c(olta), "union": c(tabm | olta),
                  "only_tabm": c(tabm & ~olta), "only_olta": c(olta & ~tabm), "neither": c(~tabm & ~olta)}
        for k in ("tabm", "olta", "union"):
            out[r][k + "_rate"] = round(out[r][k] / n, 6) if n else None
    att = {k: out["known"][k] + out["unseen"][k] for k in ("connections", "tabm", "olta", "union")}
    out["attack"] = {**att, **{k + "_rate": round(att[k] / att["connections"], 6) if att["connections"] else None
                               for k in ("tabm", "olta", "union")}}
    return out


def md(res):
    f = lambda x: "—" if x is None else f"%{100 * x:.2f}".replace(".", ",")
    L = ["# Kapı oltası + TabM birleşimi (Run %d)" % res["run"], "",
         "Plan: README \"Kapı oltası + TabM birleşimi (Run 3). Analiz planı\" (09.12.2026). Birim: bağlantı.", ""]
    for name, t in res["profiles"].items():
        L += [f"## {name} ({res['profile_sizes'][name]} hizmet)", "",
              "| Rol | Bağlantı | TabM | Olta | TabM VEYA olta | Yalnız TabM yakaladı | Yalnız olta yakaladı | İkisi de kaçırdı |",
              "|---|---|---|---|---|---|---|---|"]
        for r in ROLES:
            v = t[r]
            L.append(f"| {ROLE_TR[r]} | {v['connections']:,} | {v['tabm']:,} ({f(v['tabm_rate'])}) | {v['olta']:,} ({f(v['olta_rate'])}) | "
                     f"{v['union']:,} ({f(v['union_rate'])}) | {v['only_tabm']:,} | {v['only_olta']:,} | {v['neither']:,} |")
        a = t["attack"]
        L += [f"| **Saldırı (bilinen + görülmemiş)** | {a['connections']:,} | {f(a['tabm_rate'])} | {f(a['olta_rate'])} | "
              f"{f(a['union_rate'])} | | | |", ""]
    L += ["## Ölçütler", ""] + [f"- {k}: {v}" for k, v in res["criteria"].items()] + [""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--db", default=None)
    ap.add_argument("--full-profile", default=None, help="Kaggle port_profile.json ya da port_profile_tables.md (R2)")
    ap.add_argument("--out", default=os.path.join("outputs", "dnn_edgeiiot", "port_profile"))
    a = ap.parse_args()
    db = dbm.DB(dbm.database_url(a.db))
    gc = frames(db, a.run)
    s0 = gc[gc["scene0"] & gc["has_port"]]
    R1 = set(zip(s0["server"], s0["port"].astype(int)))
    profs = {"R1 (1. sahne)": R1, "R1 + C80": R1 | {C80}}
    if a.full_profile:
        if a.full_profile.endswith(".md"):   # port_profile_tables.md: "P1 profili (...): tcp|...|..., ..." (TCP'ler tam; liste sıralı)
            line = [l for l in open(a.full_profile, encoding="utf-8") if l.startswith("P1 profili")][0]
            P1 = [k.strip() for k in line.split(":", 1)[1].split(",")]
        else:
            P1 = json.load(open(a.full_profile, encoding="utf-8"))["profile"]["P1"]
        R2 = {(k.split("|")[1], int(k.split("|")[2])) for k in P1 if k.startswith("tcp|")}
        profs.update({"R2 (tam veri P1)": R2, "R2 + C80": R2 | {C80}})
    res = {"run": a.run, "profiles": {k: table(gc, v) for k, v in profs.items()},
           "profile_sizes": {k: len(v) for k, v in profs.items()},
           "profile_R1": sorted(f"{s}:{p}" for s, p in R1)}
    crit = {}
    for name, t in res["profiles"].items():
        crit[f"{name}: (a) birleşim normal yanlış alarm ≤ %1"] = t["normal"]["union_rate"] is not None and t["normal"]["union_rate"] <= 0.01
        if "C80" in name:
            gain = (t["attack"]["union_rate"] or 0) - (t["attack"]["tabm_rate"] or 0)
            crit[f"{name}: (b) saldırıda birleşim − TabM ≤ 1 puan (kazanç {100 * gain:.2f} puan)"] = gain <= 0.01
    res["criteria"] = crit
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"combo_run{a.run}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    txt = md(res)
    with open(os.path.join(a.out, f"combo_run{a.run}.md"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
