"""Kapı oltası (port profili), DENEY (TODO.md A). Analiz planı ve ölçütler README'de, bu koddan ÖNCE yazıldı
("Kapı oltası: deney. Analiz planı", 09.12.2026). Edge-IIoTset tam PCAP'leri, Kaggle CPU, tshark.

Birim = bağlantı (protokol + sırasız iki uç IP:port). Her normal kayıt zamana göre ikiye bölünür (capinfos ile ilk/son paket
zamanı; bağlantı ilk paketinin zamanına göre yarıya düşer): ilk yarı profil, ikinci yarı yanlış alarm testi.
Profil türleri (README):
  P1   (protokol, sunucu IP, hizmet kapısı)                       ana
  P2   (protokol, hizmet kapısı), sunucudan bağımsız
  NEG  ham hedef (protokol, hedef IP, hedef port), paket başına, hizmet kuralı yok   negatif kontrol
  C80  P1 + tcp 192.168.0.128:80                                   "80 normalde de açık olsaydı"
  P1_noModbus  P1, Modbus kaydı olmadan (Modbus = yeni cihaz)
Hizmet kapısı: port kuralı (≤ 49151 olan taraf, ikisi de öyleyse küçüğü); ön kontrolde SYN kuralıyla %99,9–100 uyum.
TCP ve UDP ayrı. Kapısız trafik (ICMP, ARP) kapsam dışı.

Kaggle (Internet açık, tshark kurulu):
  python src/demo/port_profile_dnn_edgeiiot.py --root /kaggle/input --test     (her PCAP'ten 20.000 paket: tesisat)
  python src/demo/port_profile_dnn_edgeiiot.py --root /kaggle/input            (tamamı)
  → outputs/dnn_edgeiiot/port_profile/port_profile.json ve port_profile_tables.md (--test: _test ekli)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import port_precheck_dnn_edgeiiot as pre  # noqa: E402  (find_pcaps, stream, server_side)

C80_KEY = "tcp|192.168.0.128|80"
NEWDEV = "Modbus"


def time_range(path, tshark, max_packets=0):
    """(ilk, son) paket zamanı. capinfos varsa onunla; yoksa (ya da kesik okumada okunan kısmın) tshark'la tek alanlı geçiş."""
    cap = shutil.which("capinfos") or os.path.join(os.path.dirname(tshark), "capinfos")
    if os.path.exists(cap) and not max_packets:
        r = subprocess.run([cap, "-a", "-e", "-S", "-T", "-r", path], capture_output=True, text=True)
        try:
            row = r.stdout.strip().split("\n")[-1].split("\t")
            return float(row[-2]), float(row[-1])
        except Exception:
            pass
    lo, hi = np.inf, -np.inf
    p = subprocess.Popen([tshark, "-r", path, "-n", "-T", "fields", "-e", "frame.time_epoch"]
                         + (["-c", str(max_packets)] if max_packets else []), stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    for ch in pd.read_csv(p.stdout, header=None, names=["t"], chunksize=1_000_000):
        lo, hi = min(lo, ch["t"].min()), max(hi, ch["t"].max())
    p.wait()
    return float(lo), float(hi)


def packet_keys(df):
    """Bir parça paket → TCP/UDP paketleri için bağlantı ve profil anahtarları."""
    proto = df["ip.proto"].str.split(",").str[0]
    out = []
    for pr, num, sp, dp in (("tcp", "6", "tcp.srcport", "tcp.dstport"), ("udp", "17", "udp.srcport", "udp.dstport")):
        m = (proto == num) & (df[sp] != "") & (df[dp] != "") & (df["ip.src"] != "")
        if not m.any():
            continue
        d = df[m]
        pa, pb = pd.to_numeric(d[sp], errors="coerce"), pd.to_numeric(d[dp], errors="coerce")
        ok = pa.notna() & pb.notna()
        d, pa, pb = d[ok], pa[ok].astype(int), pb[ok].astype(int)
        a_srv, _ = pre.server_side(pa, pb)
        src, dst = d["ip.src"].str.split(",").str[0], d["ip.dst"].str.split(",").str[0]
        ea = src + ":" + pa.astype(str)
        eb = dst + ":" + pb.astype(str)
        lo_, hi_ = ea.where(ea < eb, eb), eb.where(ea < eb, ea)
        sip, spt = src.where(a_srv, dst), pa.where(a_srv, pb)
        out.append(pd.DataFrame({
            "t": pd.to_numeric(d["frame.time_epoch"], errors="coerce").values,
            "proto": pr,
            "conn": (pr + "|" + lo_ + "|" + hi_).values,
            "svc": (pr + "|" + sip + "|" + spt.astype(str)).values,
            "port": (pr + "|" + spt.astype(str)).values,
            "raw": (pr + "|" + dst + "|" + pb.astype(str)).values}))
    return pd.concat(out, ignore_index=True) if out else None


def read_file(tshark, path, max_packets, mid=None):
    """Bir kayıt → (profil kümeleri ilk yarıdan [mid verilirse], bağlantı başına benzersiz anahtar satırları [test kısmı]).
    mid None → bütün bağlantılar test (saldırı kayıtları)."""
    prof = {"svc": set(), "port": set(), "raw": set()}
    first = {}                     # bağlantı → ilk paket zamanı (parçalar zaman sırasında)
    rows, n = [], 0
    for df in pre.stream(tshark, path, max_packets):
        n += len(df)
        k = packet_keys(df)
        if k is None:
            continue
        g = k.groupby("conn", sort=False)["t"].min()
        new = g[~g.index.isin(first.keys())]
        first.update(new.to_dict())
        ft = k["conn"].map(first)
        if mid is not None:
            h1 = ft < mid
            for c in ("svc", "port", "raw"):
                prof[c].update(k.loc[h1, c].unique().tolist())
            k = k[~h1]
        if len(k):
            rows.append(k[["proto", "conn", "svc", "port", "raw"]].drop_duplicates())
    test = pd.concat(rows, ignore_index=True).drop_duplicates() if rows else \
        pd.DataFrame(columns=["proto", "conn", "svc", "port", "raw"])
    return prof, test, n, len(first)


def flag_rates(test, profiles):
    """Bağlantı başına: profilde olmayan anahtar var mı (her profil türü), TCP/UDP ayrı. Oran ve sayılar."""
    res = {}
    for pr in ("tcp", "udp"):
        t = test[test["proto"] == pr]
        nconn = t["conn"].nunique()
        r = {"connections": int(nconn)}
        for name, (col, s) in profiles.items():
            if not nconn:
                r[name] = None
                continue
            miss = ~t[col].isin(s)
            flagged = t.loc[miss, "conn"].nunique()
            r[name] = round(flagged / nconn, 6)
            r[name + "_n"] = int(flagged)
        res[pr] = r
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--test", action="store_true", help="her PCAP'ten 20.000 paket (tesisat denemesi)")
    ap.add_argument("--max-packets", type=int, default=0)
    ap.add_argument("--out", default=os.path.join("outputs", "dnn_edgeiiot", "port_profile"))
    a = ap.parse_args()
    maxp = 20000 if a.test else a.max_packets
    tshark = shutil.which("tshark")
    assert tshark, "tshark yok (apt-get install -y tshark)"
    files = [f for f in pre.find_pcaps(a.root) if f[2] in ("normal", "attack")]
    print(f"{len(files)} PCAP ({sum(f[2] == 'normal' for f in files)} normal, {sum(f[2] == 'attack' for f in files)} saldırı)")
    assert files, "PCAP yok: sağ panelden Edge-IIoTset'i Input olarak ekle"

    # ---- normal: ilk yarı profil, ikinci yarı test
    dev_prof, normal_test, meta = {}, [], {}
    for path, size, role, lab, fam in files:
        if role != "normal":
            continue
        t0 = time.perf_counter()
        lo, hi = time_range(path, tshark, maxp)
        mid = lo + (hi - lo) / 2
        prof, test, n, nconn = read_file(tshark, path, maxp, mid)
        dev_prof[lab] = prof
        test["device"] = lab
        normal_test.append(test)
        meta[lab] = {"role": "normal", "packets": n, "connections": nconn, "split_time": mid,
                     "seconds": round(time.perf_counter() - t0, 1),
                     "profile_size": {k: len(v) for k, v in prof.items()}}
        print(f"  normal {lab:28s} {n:>10,} paket {nconn:>9,} bağlantı  profil P1={len(prof['svc'])} "
              f"NEG={len(prof['raw'])}  {meta[lab]['seconds']} sn", flush=True)
    normal_test = pd.concat(normal_test, ignore_index=True)

    def union(col, skip=()):
        s = set()
        for d, p in dev_prof.items():
            if d not in skip:
                s |= p[col]
        return s
    P1, P2, NEG = union("svc"), union("port"), union("raw")
    profiles = {"P1": ("svc", P1), "P2": ("port", P2), "NEG": ("raw", NEG), "C80": ("svc", P1 | {C80_KEY})}
    P1_nm = union("svc", skip=(NEWDEV,))

    res = {"plan": "README 'Kapı oltası: deney. Analiz planı' (09.12.2026)", "test_mode": bool(maxp),
           "profile": {"P1": sorted(P1), "P2": sorted(P2), "NEG_size": len(NEG)}, "normal": {}, "attack": {}, "meta": meta}
    for lab, g in normal_test.groupby("device"):
        res["normal"][lab] = flag_rates(g, profiles)
    res["normal_total"] = flag_rates(normal_test, profiles)
    # Modbus yeni cihaz (ikincil): profil Modbus'suz; Modbus ikinci yarısı
    md = normal_test[normal_test["device"] == NEWDEV]
    res["modbus_new_device"] = flag_rates(md, {"P1_noModbus": ("svc", P1_nm)})
    others = normal_test[normal_test["device"] != NEWDEV]
    res["normal_total_without_modbus_profile"] = flag_rates(others, {"P1_noModbus": ("svc", P1_nm)})

    # ---- saldırılar: bütün bağlantılar test
    for path, size, role, lab, fam in files:
        if role != "attack":
            continue
        t0 = time.perf_counter()
        _, test, n, nconn = read_file(tshark, path, maxp, None)
        r = flag_rates(test, profiles)
        r["family"] = fam
        tcp = test[test["proto"] == "tcp"]
        if len(tcp):
            top = tcp.drop_duplicates("conn")["svc"].value_counts(normalize=True).head(3)
            r["tcp_top_services"] = {k: round(float(v), 4) for k, v in top.items()}
        res["attack"][lab] = r
        meta[lab] = {"role": "attack", "family": fam, "packets": n, "connections": nconn,
                     "seconds": round(time.perf_counter() - t0, 1)}
        f = lambda x: "—" if x is None else f"%{100 * x:.1f}"
        print(f"  attack {lab:28s} {n:>10,} paket  TCP bağlantı {r['tcp']['connections']:>9,}  P1 {f(r['tcp']['P1'])}"
              f"  C80 {f(r['tcp']['C80'])}  {meta[lab]['seconds']} sn", flush=True)

    res["criteria"] = criteria(res)
    sfx = "_test" if maxp else ""
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"port_profile{sfx}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    md_txt = tables_md(res)
    with open(os.path.join(a.out, f"port_profile_tables{sfx}.md"), "w", encoding="utf-8") as fh:
        fh.write(md_txt)
    print("\n" + md_txt)


WEB80 = ["DDoS_HTTP", "DDoS_TCP", "Password", "Port_Scanning", "SQL_injection", "Vulnerability_scanner", "XSS"]
NEWPORT = ["Backdoor", "Ransomware"]


def criteria(res):
    nt = res["normal_total"]["tcp"]
    per = [v["tcp"]["P1"] for v in res["normal"].values() if v["tcp"]["P1"] is not None]
    at = res["attack"]
    get = lambda lab, k: at.get(lab, {}).get("tcp", {}).get(k)
    k1 = nt["P1"] is not None and nt["P1"] <= 0.01 and all(x <= 0.01 for x in per)
    k2 = nt["NEG"] is not None and nt["P1"] is not None and nt["NEG"] >= 0.10 and nt["NEG"] >= 10 * max(nt["P1"], 1e-9)
    tcp_fams = [l for l, v in at.items() if v["tcp"]["connections"]]
    k3a = all((get(l, "P1") or 0) >= 0.95 for l in tcp_fams)
    k3b = all(get(l, "C80") is not None and get(l, "C80") <= 0.05 for l in WEB80 if l in at)
    k3c = all(get(l, "C80") is not None and get(l, "C80") >= 0.95 for l in NEWPORT if l in at)
    return {"K1_P1_tcp_false_alarm_le_1pct": k1, "K2_NEG_ge_10x_and_10pct": k2,
            "K3a_P1_tcp_catch_ge_95_all_families": k3a, "K3b_C80_web80_le_5pct": k3b,
            "K3c_C80_backdoor_ransomware_ge_95": k3c,
            "uploading_C80": get("Uploading", "C80"),
            "modbus_new_device_P1": res["modbus_new_device"]["tcp"].get("P1_noModbus")}


def tables_md(res):
    f = lambda x: "—" if x is None else f"%{100 * x:.2f}"
    L = ["# Kapı oltası: deney tabloları", "", "Plan: README \"Kapı oltası: deney. Analiz planı\" (09.12.2026)."
         + (" **TESİSAT DENEMESİ (kesik okuma), sonuç değil.**" if res["test_mode"] else ""), "",
         "## 1. Normal trafiğin ikinci yarısında yanlış alarm (bağlantı başına)", "",
         "| Kayıt | Proto | Bağlantı | P1 (sunucu+kapı) | P2 (kapı) | NEG (ham hedef) | C80 |", "|---|---|---|---|---|---|---|"]
    rows = list(res["normal"].items()) + [("**TOPLAM**", res["normal_total"])]
    for lab, r in rows:
        for pr in ("tcp", "udp"):
            v = r[pr]
            L.append(f"| {lab} | {pr.upper()} | {v['connections']:,} | {f(v['P1'])} | {f(v['P2'])} | {f(v['NEG'])} | {f(v['C80'])} |")
    L += ["", "## 2. Saldırı kayıtlarında profilde olmayan bağlantı payı (TCP = yakalama; UDP = çoğunlukla arka plan)", "",
          "| Saldırı | Aile | Proto | Bağlantı | P1 | P2 | NEG | C80 (80 açık olsaydı) |", "|---|---|---|---|---|---|---|---|"]
    for lab, r in res["attack"].items():
        for pr in ("tcp", "udp"):
            v = r[pr]
            if not v["connections"]:
                L.append(f"| {lab} | {r['family']} | {pr.upper()} | 0 | — | — | — | — |")
                continue
            L.append(f"| {lab} | {r['family']} | {pr.upper()} | {v['connections']:,} | {f(v['P1'])} | {f(v['P2'])} | "
                     f"{f(v['NEG'])} | {f(v['C80'])} |")
    m = res["modbus_new_device"]
    L += ["", "## 3. Modbus yeni cihaz (profil Modbus'suz)", "",
          f"- Modbus ikinci yarısı: TCP {m['tcp']['connections']:,} bağlantının {f(m['tcp'].get('P1_noModbus'))}'i, "
          f"UDP {m['udp']['connections']:,} bağlantının {f(m['udp'].get('P1_noModbus'))}'i profilde değil.",
          f"- Diğer 9 kaydın yanlış alarmı (aynı profil): TCP "
          f"{f(res['normal_total_without_modbus_profile']['tcp'].get('P1_noModbus'))}.", "",
          "## 4. Ölçütler", ""] + [f"- {k}: {v}" for k, v in res["criteria"].items()]
    L += ["", f"P1 profili ({len(res['profile']['P1'])} hizmet): " + ", ".join(res["profile"]["P1"][:40]), ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
