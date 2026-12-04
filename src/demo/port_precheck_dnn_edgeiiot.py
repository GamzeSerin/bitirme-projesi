"""Kapı oltası (port profili), ÖN KONTROL (TODO.md A; tanımlayıcı, ölçüt yok). Edge-IIoTset tam PCAP'leri, Kaggle CPU.

Sorular (analiz planı ve ölçüt bu çıktı görüldükten SONRA değil, ÖNCE ayrı commit'le yazılacak; bu yalnız veriyi tanır):
  1. Normal cihaz kayıtlarında hangi IP'ler ve hangi HİZMET kapıları (sunucu IP + protokol + port) var?
  2. Saldırı kayıtlarının hedefleri normal cihazların IP'leriyle örtüşüyor mu? (cihaz mı, alt ağ mı, ağ bazlı profil mi)
  3. Her saldırı ailesi hangi hizmet kapılarını kullanıyor: o hedefte normalde açık olan kapı mı (tanıdık), yoksa yeni mi?
     Özellikle (Run 3 ipucu): 192.168.0.128 normal trafikte 80'i kullanıyor mu? (SQL injection oraya 80'den gidiyor.)
  4. Hizmet kapısını bulma kuralları ne kadar örtüşüyor? (a) SYN kuralı: yalnız SYN (ACK'siz) paketin hedefi sunucudur;
     (b) port kuralı: portu ≤ 49151 olan taraf, ikisi de öyleyse küçüğü. Paket başına (b) uygulanır; SYN paketlerinde (a)
     ile karşılaştırılır (uyum oranı). Kayıtta SYN'i olmayan bağlantılarda yalnız (b) kullanılabilir.
TCP ve UDP AYRI satırlarda (model UDP'yi hiç görmedi, replay UDP'yi atıyor). ARP/ICMP sayılır, kapı yok.

Okuma: tshark -T fields akış halinde (parça parça), bellek PCAP boyutundan bağımsız. --max-packets ile kesilebilir
(0 = tamamı). Saldırı ailesi dosya adından (Edge-IIoTset adlandırması), normal cihaz klasör adından.

Kaggle (Internet açık; tshark yoksa: apt-get install -y tshark):
  python src/demo/port_precheck_dnn_edgeiiot.py --root /kaggle/input --list        (dosyaları ve rollerini göster)
  python src/demo/port_precheck_dnn_edgeiiot.py --root /kaggle/input --test        (her PCAP'ten 2.000 paket: tesisat)
  python src/demo/port_precheck_dnn_edgeiiot.py --root /kaggle/input              (tamamı)
  → outputs/dnn_edgeiiot/port_profile/precheck.json ve precheck_tables.md
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import pandas as pd

FIELDS = ["frame.time_epoch", "eth.type", "ip.src", "ip.dst", "ip.proto", "tcp.srcport", "tcp.dstport", "udp.srcport",
          "udp.dstport", "tcp.flags.syn", "tcp.flags.ack"]
ATTACK_KEYS = [("backdoor", "Backdoor"), ("ddos_http", "DDoS_HTTP"), ("icmp", "DDoS_ICMP"), ("tcp_syn", "DDoS_TCP"),
               ("ddos_tcp", "DDoS_TCP"), ("ddos_udp", "DDoS_UDP"), ("mitm", "MITM"), ("fingerprint", "Fingerprinting"),
               ("password", "Password"), ("port_scan", "Port_Scanning"), ("ransom", "Ransomware"),
               ("sql", "SQL_injection"), ("upload", "Uploading"), ("vulnerab", "Vulnerability_scanner"), ("xss", "XSS")]
SERVICES = {21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP", 53: "DNS", 80: "HTTP", 443: "HTTPS", 502: "Modbus",
            1883: "MQTT", 8080: "HTTP-alt", 8883: "MQTT-TLS", 5353: "mDNS", 123: "NTP", 67: "DHCP", 68: "DHCP"}


def role_of(path):
    """(rol, etiket, aile): normal cihaz klasör adından, saldırı dosya adından."""
    low = path.lower().replace(" ", "_").replace("-", "_")
    name = os.path.basename(low)
    stem = re.sub(r"\.pcap(ng)?$", "", os.path.basename(path), flags=re.I)
    if name.startswith("normal"):
        return "normal", re.sub(r"^normal[_\s-]*", "", stem, flags=re.I), "BENIGN"
    if "/normal_traffic/" in low or "normal" in low.split(os.sep)[-2]:
        dev = os.path.basename(os.path.dirname(path))
        if dev.lower().replace(" ", "_") in ("normal_traffic", "normal"):
            dev = stem
        return "normal", dev, "BENIGN"
    for k, lab in ATTACK_KEYS:
        if k in name:
            try:
                from common.taxonomy import edgeiiot_category
                fam = edgeiiot_category(lab)
            except Exception:
                fam = None
            return "attack", lab, fam
    return "unknown", os.path.basename(path), None


def find_pcaps(root):
    files = sorted(set(glob.glob(os.path.join(root, "**", "*.pcap"), recursive=True)
                       + glob.glob(os.path.join(root, "**", "*.pcapng"), recursive=True)))
    return [(f, os.path.getsize(f), *role_of(f)) for f in files]


def stream(tshark, path, max_packets, chunk=400000):
    cmd = [tshark, "-r", path, "-n", "-T", "fields", "-E", "separator=\t", "-E", "occurrence=f"]
    if max_packets:
        cmd += ["-c", str(max_packets)]
    for f in FIELDS:
        cmd += ["-e", f]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    yield from pd.read_csv(proc.stdout, sep="\t", header=None, names=FIELDS, dtype=str, chunksize=chunk,
                           keep_default_na=False, quoting=3, on_bad_lines="skip")
    proc.wait()


def server_side(pa, pb):
    """Port kuralı: ≤ 49151 olan taraf, ikisi de öyleyse küçüğü; hiçbiri değilse küçüğü (belirsiz) → (a sunucu mu, belirsiz mi)."""
    sa, sb = pa <= 49151, pb <= 49151
    a_srv = (sa & ~sb) | (sa & sb & (pa < pb)) | (~sa & ~sb & (pa < pb))
    return a_srv, ~sa & ~sb


def scan(tshark, path, max_packets):
    st = {"packets": 0, "tcp": 0, "udp": 0, "arp": 0, "icmp": 0, "other": 0,
          "syn_only": 0, "syn_rule_agree": 0, "ambiguous_ports": {"tcp": 0, "udp": 0}}
    ips = Counter()
    svc = {"tcp": defaultdict(lambda: [0, 0]), "udp": defaultdict(lambda: [0, 0])}   # (ip, port) -> [paket, SYN]
    clients = {"tcp": defaultdict(set), "udp": defaultdict(set)}                     # (ip, port) -> istemci IP'leri
    t0 = time.perf_counter()
    for df in stream(tshark, path, max_packets):
        n = len(df)
        st["packets"] += n
        proto = df["ip.proto"].str.split(",").str[0]
        arp = df["eth.type"].str.contains("0x0806", na=False)
        st["arp"] += int(arp.sum())
        st["icmp"] += int((proto == "1").sum())
        for side in ("ip.src", "ip.dst"):
            ips.update(df.loc[df[side] != "", side].tolist())
        for pr, num, sp, dp in (("tcp", "6", "tcp.srcport", "tcp.dstport"), ("udp", "17", "udp.srcport", "udp.dstport")):
            m = (proto == num) & (df[sp] != "") & (df[dp] != "")
            st[pr] += int(m.sum())
            if not m.any():
                continue
            d = df[m]
            pa, pb = pd.to_numeric(d[sp], errors="coerce"), pd.to_numeric(d[dp], errors="coerce")
            ok = pa.notna() & pb.notna()
            d, pa, pb = d[ok], pa[ok].astype(int), pb[ok].astype(int)
            a_srv, amb = server_side(pa, pb)
            st["ambiguous_ports"][pr] += int(amb.sum())
            sip = d["ip.src"].where(a_srv, d["ip.dst"])
            spt = pa.where(a_srv, pb)
            cip = d["ip.dst"].where(a_srv, d["ip.src"])
            syn = pd.Series(False, index=d.index)
            if pr == "tcp":
                syn = (d["tcp.flags.syn"].isin(["1", "True"])) & (~d["tcp.flags.ack"].isin(["1", "True"]))
                st["syn_only"] += int(syn.sum())
                # SYN kuralı: hedef sunucudur; port kuralı aynı tarafı seçti mi?
                st["syn_rule_agree"] += int((syn & ~a_srv).sum())
            g = pd.DataFrame({"ip": sip.values, "port": spt.values, "syn": syn.values, "c": cip.values})
            agg = g.groupby(["ip", "port"]).agg(n=("syn", "size"), s=("syn", "sum"))
            for (ip, port), r in agg.iterrows():
                v = svc[pr][(ip, int(port))]
                v[0] += int(r["n"])
                v[1] += int(r["s"])
            for (ip, port), cs in g.groupby(["ip", "port"])["c"]:
                cl = clients[pr][(ip, int(port))]
                if len(cl) < 50:
                    cl.update(cs.unique()[:50].tolist())
        st["other"] = st["packets"] - st["tcp"] - st["udp"] - st["arp"] - st["icmp"]
    st["seconds"] = round(time.perf_counter() - t0, 1)
    st["syn_rule_agreement"] = round(st["syn_rule_agree"] / st["syn_only"], 4) if st["syn_only"] else None
    out = {"stats": st, "top_ips": ips.most_common(12), "services": {}}
    for pr in ("tcp", "udp"):
        rows = sorted(svc[pr].items(), key=lambda kv: -kv[1][0])
        tot = sum(v[0] for _, v in rows) or 1
        out["services"][pr] = [{"ip": ip, "port": port, "name": SERVICES.get(port), "packets": v[0], "syn": v[1],
                                "share": round(v[0] / tot, 4), "n_clients": len(clients[pr][(ip, port)]),
                                "clients_sample": sorted(clients[pr][(ip, port)])[:5]}
                               for (ip, port), v in rows[:25]]
    return out


def subnet(ip):
    return ".".join(ip.split(".")[:3]) if ip and ip.count(".") == 3 else ip


def cross(results):
    """Normal profili (hizmet kapıları, IP'ler, alt ağlar) ↔ saldırıların hedefleri ve kapıları."""
    norm_svc = {"tcp": defaultdict(int), "udp": defaultdict(int)}
    norm_ips, norm_subnets = set(), set()
    for r in results:
        if r["role"] != "normal":
            continue
        for ip, n in r["scan"]["top_ips"]:
            norm_ips.add(ip)
            norm_subnets.add(subnet(ip))
        for pr in ("tcp", "udp"):
            for s in r["scan"]["services"][pr]:
                if s["share"] >= 0.001:
                    norm_svc[pr][(s["ip"], s["port"])] += s["packets"]
    norm_ports = {pr: {p for (_, p) in norm_svc[pr]} for pr in norm_svc}
    rows = []
    for r in results:
        if r["role"] != "attack":
            continue
        for pr in ("tcp", "udp"):
            for s in r["scan"]["services"][pr][:8]:
                if s["share"] < 0.01:
                    continue
                rows.append({"attack": r["label"], "family": r["family"], "proto": pr, "target": s["ip"], "port": s["port"],
                             "name": s["name"], "share_of_attack_pkts": s["share"],
                             "target_ip_in_normal": s["ip"] in norm_ips,
                             "target_subnet_in_normal": subnet(s["ip"]) in norm_subnets,
                             "same_ip_port_in_normal": (s["ip"], s["port"]) in norm_svc[pr],
                             "port_in_normal_anywhere": s["port"] in norm_ports[pr]})
    # Run 3 ipucu: 192.168.0.128 normal trafikte hangi kapıları kullanıyor?
    q = {pr: sorted({p for (ip, p) in norm_svc[pr] if ip == "192.168.0.128"}) for pr in norm_svc}
    return {"normal_services": {pr: [{"ip": ip, "port": p, "packets": n} for (ip, p), n in
                                     sorted(norm_svc[pr].items(), key=lambda kv: -kv[1])] for pr in norm_svc},
            "normal_ips": sorted(norm_ips), "normal_subnets": sorted(norm_subnets), "attack_targets": rows,
            "q_192_168_0_128_normal_ports": q}


def tables_md(res):
    L = ["# Kapı oltası ön kontrolü: tablolar", ""]
    L += ["## 1. Kayıtlar", "", "| Kayıt | Rol | Paket | TCP | UDP | Diğer | SYN kuralı uyumu | En sık hizmet kapısı (TCP) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in res["files"]:
        s = r["scan"]["stats"]
        top = r["scan"]["services"]["tcp"][:1]
        t = f"{top[0]['ip']}:{top[0]['port']} ({top[0]['name'] or '?'}) %{top[0]['share'] * 100:.0f}" if top else "—"
        syn = "—" if s["syn_rule_agreement"] is None else f"%{s['syn_rule_agreement'] * 100:.1f}"
        L.append(f"| {r['label']} | {r['role']} | {s['packets']:,} | {s['tcp']:,} | {s['udp']:,} | "
                 f"{s['arp'] + s['icmp'] + s['other']:,} | {syn} | {t} |")
    c = res["cross"]
    L += ["", "## 2. Normal hizmet kapıları (TCP)", "", "| Sunucu | Port | Paket |", "|---|---|---|"]
    L += [f"| {s['ip']} | {s['port']} | {s['packets']:,} |" for s in c["normal_services"]["tcp"][:20]]
    L += ["", "## 2b. Normal hizmet kapıları (UDP, ayrı)", "", "| Sunucu | Port | Paket |", "|---|---|---|"]
    L += [f"| {s['ip']} | {s['port']} | {s['packets']:,} |" for s in c["normal_services"]["udp"][:20]]
    L += ["", f"Normal alt ağlar: {', '.join(c['normal_subnets'])}", "",
          f"192.168.0.128'in normal trafikte kullandığı kapılar: TCP {c['q_192_168_0_128_normal_ports']['tcp']}, "
          f"UDP {c['q_192_168_0_128_normal_ports']['udp']}", ""]
    L += ["## 3. Saldırıların hedefleri ve kapıları", "",
          "| Saldırı | Aile | Proto | Hedef | Port | Pay | Hedef IP normalde var | Alt ağ normalde var | Bu IP:port normalde açık | Port normalde herhangi yerde |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    yn = lambda b: "evet" if b else "HAYIR"
    for a in c["attack_targets"]:
        L.append(f"| {a['attack']} | {a['family']} | {a['proto']} | {a['target']} | {a['port']} {a['name'] or ''} | "
                 f"%{a['share_of_attack_pkts'] * 100:.0f} | {yn(a['target_ip_in_normal'])} | {yn(a['target_subnet_in_normal'])} | "
                 f"{yn(a['same_ip_port_in_normal'])} | {yn(a['port_in_normal_anywhere'])} |")
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="/kaggle/input")
    p.add_argument("--max-packets", type=int, default=0)
    p.add_argument("--list", action="store_true")
    p.add_argument("--test", action="store_true", help="her PCAP'ten 2.000 paket")
    p.add_argument("--out-dir", default="outputs/dnn_edgeiiot/port_profile")
    a = p.parse_args()
    files = find_pcaps(a.root)
    print(f"{len(files)} PCAP bulundu ({sum(f[1] for f in files) / 1e9:.1f} GB)")
    for f, size, role, lab, fam in files:
        print(f"  {role:7s} {lab:28s} {fam or '':11s} {size / 1e6:9.1f} MB  {f}")
    if a.list:
        return
    tshark = shutil.which("tshark")
    if not tshark:
        raise SystemExit("tshark yok: apt-get install -y tshark")
    print(subprocess.run([tshark, "--version"], capture_output=True, text=True).stdout.splitlines()[0])
    cap = 2000 if a.test else a.max_packets
    results = []
    for f, size, role, lab, fam in files:
        if role == "unknown":
            continue
        sc = scan(tshark, f, cap)
        s = sc["stats"]
        print(f"  {lab:28s} {s['packets']:>10,} paket (TCP {s['tcp']:,} UDP {s['udp']:,}) {s['seconds']} sn; "
              f"SYN kuralı uyumu {s['syn_rule_agreement']}")
        results.append({"file": os.path.relpath(f, a.root), "role": role, "label": lab, "family": fam, "scan": sc})
    import numpy as np
    import sklearn
    res = {"note": "ön kontrol (tanımlayıcı; ölçüt yok)", "max_packets": cap, "test": a.test,
           "env": {"pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
           "files": results, "cross": cross(results)}
    os.makedirs(a.out_dir, exist_ok=True)
    tag = "_test" if a.test else ""
    with open(os.path.join(a.out_dir, f"precheck{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    md = tables_md(res)
    with open(os.path.join(a.out_dir, f"precheck_tables{tag}.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
