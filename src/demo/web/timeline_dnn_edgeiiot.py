"""Canlı demo, 5. adım (arayüz): kayıtlı bir oynatmadan sahneli sunum zaman çizelgesi ve analist kararları.

Akış: replay_dnn_edgeiiot.py --db oynatmayı veritabanına yazar (runs, sources, packets, connections, alerts). Arayüz bu
kaydı KENDİ saatiyle sahne sahne oynatır (kayıttan oynatma; sunumda modelin hızına bağlı değildir). Kararlar (NORMAL /
SALDIRI / KONTROL / ALARM) ve bağlantılar veritabanındaki gerçek değerlerdir; arayüz yalnız nereye/ne zaman çizileceğini seçer.

Kaynakların rolü (sources.kind + dosya adı):
  normal   kind 'normal' ve dosya adı yeni cihaz kalıbına uymuyor (arka plan: bütün sahnelerde akar)
  newdev   kind 'normal' ve dosya adı yeni cihaz kalıbına uyuyor (varsayılan 'modbus'; eğitimde neredeyse hiç yok)
  known    kind 'bilinen'   (modelin eğitimde gördüğü saldırı ailesi)
  unseen   kind 'GÖRÜLMEMİŞ' (senaryonun dışarıda bıraktığı aile)

Sahneler (her biri W sunum saniyesi, arka arkaya): 1 Normal akış (yalnız normal), 2 Bilinen saldırı (+known),
3 Görülmemiş saldırı (+unseen), 4 Yeni cihaz (+newdev).
ZAMAN SIKIŞTIRMA (27.11.2026, ilk gerçek oynatmadan sonra): PCAP'lerin kayıt süreleri çok farklı (20 bin paket: Water_Level
29 sn, Temperature 20 dk, Modbus 16 gün). Bu yüzden zaman penceresi değil PAKET SIRASI kullanılır: her normal kaynağın paketleri
kayıt sırasıyla 4 eşit parçaya bölünür, sahne k k'inci parçayı oynatır; özel kaynağın bütün paketleri kendi sahnesinde oynar.
Bir parçanın i'nci paketi sahnenin başından W·i/n saniye sonra gösterilir (kayıt zamanı sıkıştırılır, sıra ve kararlar aynen
korunur). Sahne bilgisine her kaynağın gerçek kayıt süresi yazılır; arayüz "kayıt zamanı sıkıştırıldı" der.

Bağlantının sonucu (gösterim; bağlantı kuralı ve kararlar değişmez):
  bilinmeyen (analist kuyruğu)  içerik taşıyan (tcp.len > 0) en az bir paketi ALARM ya da KONTROL. Model "tanımıyorum / emin
                                değilim" dedi. Aynı bağlantıda SALDIRI paketi de varsa ayrıca "engellendi" (blocked) işaretlenir.
  SALDIRI (engellendi)          SALDIRI paketi var, içerikli ALARM/KONTROL yok: model bildiği bir saldırı sanıp kendisi durdurdu.
  NORMAL                        ikisi de yok.
Neden ayrı: görülmemiş saldırıda (WEB) paketlerin bir kısmını model bilinen bir aileye benzetiyor (ilk oynatmada SQL_injection
paketlerinin %68'i SALDIRI, %32'si ALARM). Eski gösterim "SALDIRI varsa engellendi" diyerek bu bağlantıların hepsini analistten
saklıyordu; doğrusu ikisini birlikte göstermek.

Kayma göstergesi (README #14): saniye başına (sunum zamanı)
  alert_rate   son 10 sn'de başlayan bağlantıların analist kuyruğuna giden payı
  novel_share  son 10 sn'deki paketlerin "eğitimde hiç görülmemiş vektör" payı, packets.novel sütunu VARSA;
               yoksa ALARM + KONTROL paketlerinin payı (model şüphesi) ve novel_source = 'model_suphesi'.
Uyarı eşiği (ikisi birden): alert_rate > 0,05 ve novel_share > 0,10 (sabit, sunum için seçildi; deney değildir).

Analist kararı: alerts.status ('acik' → 'saldiri_onay' / 'yanlis_alarm' / 'inceleniyor' / 'cihaz_tanit' / 'engelle'),
analyst_note.

Simurg arayüzü için eklenenler (04.12.2026; hepsi tam paketlerden, seyreltmeden önce):
  series.counts   saniye başına BİRİKİMLİ sayılar: paket, bağlantı, engellendi, analiste giden, normal; rol başına
                  bağlantı ve yakalanan (<rol>_conn, <rol>_caught). Bağlantı (kaynak, anahtar) başına BİR KEZ, ilk paketinin
                  sunum zamanında sayılır (sahneye bölünme çift saymaz); "analiste" ve "engellendi" aynı bağlantıda birlikte
                  olabilir, "normal" ikisi de olmayandır. yakalandı = engellendi VEYA analiste = bağlantı kuralı (flagged).
                  Arayüzün üç göstergesi (04.12.2026): saldırı yakalama = (known+unseen)_caught / (known+unseen)_conn;
                  normal trafikte yanlış alarm = normal_caught / normal_conn; yeni cihaz = newdev_caught (newdev_conn içinde).
  series.signal   saniye başına (son 1 sn) İÇERİKLİ (tcp.len > 0) paketlerin alarm_margin ve guard_margin %95'liği
                  (04.12.2026: boş paketler çıkarıldı; normal trafikteki ALARM'ların çoğu boş ACK/SYN, bağlantı kuralı onları
                  saymıyor, grafik de saymamalı). İkisi de eşiğe uzaklıktır, kalibrasyon
                  IQR'si biriminde; 0 = eşik (alarm: anlaşmazlık > kalibrasyonun %95'i; bekçi: enerji eşiği). Arayüzün
                  sapma grafiği bu iki seriyi ve 0 çizgisini çizer.
  incidents       olaylar (incidents() docstring'i; README "olay (incident) düzeyi"); series.counts'ta inc_<tür>, inc_analyst.
  by_role         rol başına (normal / yeni cihaz / bilinen / görülmemiş) bağlantı, engellendi, analiste, yakalandı
                  (= engellendi VEYA analiste). Kapanış ekranındaki "görülmemiş saldırı yakalama" = unseen.caught / connections.
  packets.disagree      ham üye anlaşmazlığı (H(ortalama P) − ortalama H(üye P)); run.tau_alarm ile karşılaştırılır.
  packets.dissent_mask  ayrılan üyeler maskesi (replay 04.12.2026'dan itibaren yazar; eski kayıtlarda -1 = bilinmiyor).
  bağlantıda xai1  hangi sinyal: 'anlasmazlik' (ALARM paketi var), 'enerji' (KONTROL var, ALARM yok), ikisi de eşik
                  üstündeyse 'ikisi' (içerikli paketlerden birinde alarm_margin > 0 VE bir başkasında/aynısında guard_margin > 0).
"""

import json
import re

import numpy as np
import pandas as pd

SCENES = [("normal", "Normal akış", None), ("known", "Bilinen saldırı", "known"),
          ("unseen", "Görülmemiş saldırı", "unseen"), ("newdev", "Yeni cihaz", "newdev")]
STATUSES = {"acik", "saldiri_onay", "yanlis_alarm", "inceleniyor", "cihaz_tanit", "engelle", "normal_say"}
MEMBERS = 32   # TabM topluluğundaki üye sayısı (k); konsey halkası
DRIFT_WIN, ALERT_HI, NOVEL_HI = 10.0, 0.05, 0.10


def _df(db, sql, params, cols):
    return pd.DataFrame(db.execute(sql, params).fetchall(), columns=cols)


def list_runs(db):
    rows = db.execute("SELECT id, created_at, scenario, n_packets, note FROM runs ORDER BY id DESC").fetchall()
    return [{"id": r[0], "created_at": str(r[1]), "scenario": r[2], "n_packets": r[3], "note": r[4]} for r in rows]


def has_column(db, table, col):
    try:
        db.execute(f"SELECT {col} FROM {table} LIMIT 1").fetchall()
        return True
    except Exception:
        db.conn.rollback()
        return False


def roles(sources, newdev_pattern):
    pat = re.compile(newdev_pattern, re.I)

    def role(r):
        k = str(r["kind"] or "")
        if k.lower() == "normal":
            return "newdev" if pat.search(str(r["pcap"])) else "normal"
        if k.lower() == "bilinen":
            return "known"
        # replay 'GÖRÜLMEMİŞ' yazar; büyük İ'nin lower() hali i + birleşik nokta olduğundan kök üzerinden bakılır
        return "unseen" if "RÜLMEM" in k.upper() or "RULMEM" in k.upper() else "other"
    return sources.assign(role=sources.apply(role, axis=1))


def device_name(pcap):
    stem = re.sub(r"\.pcap(ng)?$", "", str(pcap), flags=re.I)
    stem = re.sub(r"^(normal|attack)[_\s-]+", "", stem, flags=re.I)   # dosya adı ön eki (Normal_Water_Level)
    return re.sub(r"[_\s]+", " ", stem).strip()


def _place(pk, src, window):
    """Her pakete sahne ve sunum zamanı ver (paket sırasıyla sıkıştırma; docstring)."""
    pk = pk.sort_values(["source_id", "t_rel"], kind="stable")
    pk["scene"], pk["t"] = -1, np.nan
    role_of = dict(zip(src["id"], src["role"]))
    for sid, g in pk.groupby("source_id", sort=False):
        role, n = role_of.get(sid), len(g)
        if role == "normal":
            part = np.minimum((np.arange(n) * len(SCENES)) // max(n, 1), len(SCENES) - 1)
            start = np.searchsorted(part, part, side="left")
            size = np.bincount(part, minlength=len(SCENES))[part]
            scene, frac = part, (np.arange(n) - start) / np.maximum(size, 1)
        else:
            k = next((i for i, s in enumerate(SCENES) if s[2] == role), None)
            if k is None:
                continue
            scene, frac = np.full(n, k), np.arange(n) / max(n, 1)
        pk.loc[g.index, "scene"] = scene
        pk.loc[g.index, "t"] = scene * window + frac * window
    return pk[pk["scene"] >= 0].sort_values("t", kind="stable").reset_index(drop=True)


def timeline(db, run_id, window=30.0, newdev_pattern="modbus", max_per_source_scene=3000, max_connections=3000,
             incident_window=60.0, taught=None):
    """Sunum zaman çizelgesi (JSON'a hazır sözlük)."""
    run = db.execute("SELECT id, scenario, unseen_family, known_classes, tau_alarm, tau_guard, n_packets "
                     "FROM runs WHERE id = ?", (run_id,)).fetchone()
    if run is None:
        raise KeyError(run_id)
    known = run[3] if isinstance(run[3], list) else json.loads(run[3] or "[]")
    src = roles(_df(db, "SELECT id, pcap, label, family, kind, n_packets FROM sources WHERE run_id = ?", (run_id,),
                    ["id", "pcap", "label", "family", "kind", "n_packets"]), newdev_pattern)
    novel_col = has_column(db, "packets", "novel")
    mask_col = has_column(db, "packets", "dissent_mask")
    pcols = ["source_id", "t_rel", "frame", "decision", "pred_class", "alarm_margin", "guard_margin", "disagree", "tcp_len",
             "conn_key"] + (["novel"] if novel_col else []) + (["dissent_mask"] if mask_col else [])
    pk = _df(db, f"SELECT {', '.join(pcols)} FROM packets WHERE run_id = ?", (run_id,), pcols)
    conn = _df(db, "SELECT id, source_id, conn_key, end_a, end_b, n_packets, n_content, n_saldiri, n_kontrol, n_alarm, "
                   "top_pred_class, max_alarm_margin, flagged, reason, first_t, last_t FROM connections WHERE run_id = ?",
               (run_id,),
               ["id", "source_id", "conn_key", "end_a", "end_b", "n_packets", "n_content", "n_saldiri", "n_kontrol",
                "n_alarm", "top_pred_class", "max_alarm_margin", "flagged", "reason", "first_t", "last_t"])
    al = _df(db, "SELECT id, connection_id, kind, status, analyst_note, explanation FROM alerts WHERE run_id = ?",
             (run_id,), ["id", "connection_id", "kind", "status", "analyst_note", "explanation"])
    role_of = dict(zip(src["id"], src["role"]))
    span = pk.groupby("source_id")["t_rel"].agg(lambda s: float(s.max() - s.min()))
    pk = _place(pk, src, window)
    pk["role"] = pk["source_id"].map(role_of)
    pk["dissent_mask"] = (pd.to_numeric(pk["dissent_mask"], errors="coerce").fillna(-1).astype(np.int64)
                          if mask_col else np.int64(-1))

    # ---- bağlantı sonucu paketlerden (docstring): içerikli ALARM/KONTROL → bilinmeyen; SALDIRI → engellendi
    pk["_unk"] = (pk["tcp_len"] > 0) & pk["decision"].isin(["ALARM", "KONTROL"])
    pk["_alm"] = (pk["tcp_len"] > 0) & (pk["decision"] == "ALARM")
    pk["_sal"] = pk["decision"] == "SALDIRI"
    pk["_am"] = pk["alarm_margin"].where(pk["tcp_len"] > 0)
    pk["_gm"] = pk["guard_margin"].where(pk["tcp_len"] > 0)
    key = ["scene", "source_id", "conn_key"]
    cs = pk.groupby(key).agg(t=("t", "min"), unk=("_unk", "any"), alm=("_alm", "any"), sal=("_sal", "any"),
                             am=("_am", "max"), gm=("_gm", "max"), npk=("t", "size")).reset_index()
    t_unk = pk[pk["_unk"]].groupby(key)["t"].min().rename("t_alert").reset_index()
    cs = cs.merge(t_unk, on=key, how="left").merge(conn, on=["source_id", "conn_key"], how="left")
    cs["role"] = cs["source_id"].map(role_of)
    cs["outcome"] = np.where(cs["unk"], np.where(cs["alm"], "ALARM", "KONTROL"), np.where(cs["sal"], "SALDIRI", "NORMAL"))
    alert_of = {int(r.connection_id): r for r in al.itertuples(index=False)}

    connections, alerts = [], []
    for r in cs.itertuples(index=False):
        cid = int(r.id) if pd.notna(r.id) else None
        am, gm = (None if pd.isna(r.am) else float(r.am)), (None if pd.isna(r.gm) else float(r.gm))
        xai1 = None
        if r.unk:
            xai1 = ("ikisi" if (am or -1) > 0 and (gm or -1) > 0 else "anlasmazlik" if r.alm else "enerji")
        c = {"id": cid, "t": round(float(r.t), 3), "scene": int(r.scene), "source_id": int(r.source_id), "role": r.role,
             "src": r.end_a, "dst": r.end_b, "n_scene_packets": int(r.npk), "xai1": xai1,
             "max_alarm_margin": None if am is None else round(am, 2), "max_guard_margin": None if gm is None else round(gm, 2),
             "outcome": r.outcome, "blocked": bool(r.sal), "to_analyst": bool(r.unk),
             "pred": r.top_pred_class if isinstance(r.top_pred_class, str) else None}
        connections.append(c)
        a = alert_of.get(cid) if cid is not None else None
        if r.unk and a is not None:
            expl = a.explanation
            alerts.append({"id": int(a.id), "connection_id": cid, "scene": int(r.scene), "source_id": int(r.source_id),
                           "role": r.role, "xai1": xai1, "max_guard_margin": c["max_guard_margin"],
                           "t": round(float(r.t_alert), 3), "kind": a.kind, "status": a.status, "note": a.analyst_note,
                           "explanation": expl if isinstance(expl, (dict, list)) else (json.loads(expl) if expl else None),
                           "src": r.end_a, "dst": r.end_b, "outcome": r.outcome, "blocked": bool(r.sal), "pred": c["pred"],
                           "n_packets": int(r.n_packets), "n_content": int(r.n_content), "n_saldiri": int(r.n_saldiri),
                           "n_kontrol": int(r.n_kontrol), "n_alarm": int(r.n_alarm),
                           "max_alarm_margin": None if pd.isna(r.max_alarm_margin) else round(float(r.max_alarm_margin), 2)})
    connections.sort(key=lambda c: c["t"])
    alerts.sort(key=lambda a: a["t"])
    all_conn = list(connections)

    # ---- sahneler (sayılar seyreltilmeden önce, TAM)
    scenes = []
    for k, (key_, name, special) in enumerate(SCENES):
        chunk = pk[pk["scene"] == k]
        cnt = chunk["decision"].value_counts().to_dict()
        cc = [c for c in all_conn if c["scene"] == k]
        srcs = []
        for sid, g in chunk.groupby("source_id"):
            row = src.set_index("id").loc[sid]
            srcs.append({"source_id": int(sid), "name": device_name(row["pcap"]), "role": role_of[sid],
                         "n_packets": int(len(g)), "record_seconds": round(float(span.get(sid, 0.0)), 1),
                         "counts": {d: int((g["decision"] == d).sum()) for d in ("NORMAL", "SALDIRI", "KONTROL", "ALARM")}})
        scenes.append({"key": key_, "name": name, "start": k * window, "end": (k + 1) * window,
                       "has_special": bool(special is None or (pk["role"] == special).any()),
                       "counts": {d: int(cnt.get(d, 0)) for d in ("NORMAL", "SALDIRI", "KONTROL", "ALARM")},
                       "conn": {"total": len(cc), "blocked": sum(c["blocked"] for c in cc),
                                "to_analyst": sum(c["to_analyst"] for c in cc),
                                "blocked_and_analyst": sum(c["blocked"] and c["to_analyst"] for c in cc)},
                       "sources": srcs})

    # ---- kayma göstergesi (saniyelik, tam paketlerden)
    total = len(SCENES) * window
    ct = np.array([c["t"] for c in all_conn])
    cf = np.array([c["to_analyst"] for c in all_conn], bool)
    pt = pk["t"].to_numpy()
    pn = pk["novel"].to_numpy(bool) if novel_col else pk["decision"].isin(["ALARM", "KONTROL"]).to_numpy()
    drift = []
    for s in np.arange(0, int(np.ceil(total)) + 1):
        cm = (ct > s - DRIFT_WIN) & (ct <= s)
        lo, hi = np.searchsorted(pt, s - DRIFT_WIN, side="right"), np.searchsorted(pt, s, side="right")
        ar = float(cf[cm].mean()) if cm.any() else 0.0
        ns = float(pn[lo:hi].mean()) if hi > lo else 0.0
        drift.append({"t": int(s), "alert_rate": round(ar, 4), "novel_share": round(ns, 4),
                      "warn": bool(ar > ALERT_HI and ns > NOVEL_HI)})

    # ---- Simurg: birikimli sayaçlar ve iki sinyal (saniyelik, tam veriden; docstring)
    # Bağlantı TEK KEZ sayılır: (kaynak, bağlantı anahtarı) başına, sahnelerden bağımsız (normal kaynaklar 4 sahneye
    # bölündüğünden bir bağlantı iki sahnede görünebilir). Sonuç bütün paketlerinden; ilk paketinin zamanında sayılır.
    # yakalandı = engellendi VEYA analiste = veritabanındaki bağlantı kuralı (flagged), terminal özetiyle aynı.
    secs = np.arange(0, int(np.ceil(total)) + 1)
    pk["_s0"] = pk["scene"] == 0
    gc = pk.groupby(["source_id", "conn_key"]).agg(t0=("t", "min"), unk=("_unk", "any"), sal=("_sal", "any"),
                                                   scene0=("_s0", "any")).reset_index()
    gc["role"] = gc["source_id"].map(role_of)
    gc = gc.sort_values("t0", kind="stable")
    taught = profile_entries(db, run_id) if taught is None else taught   # ölçüm betiği veritabanına yazmadan dener
    inc_list = incidents(gc, conn, al, role_of, window=incident_window,
                         taught=[(e["server"], e["port"], e["t_added"]) for e in taught if e.get("kind", "profile") != "block"],
                         blocked=[(e["server"], e["t_added"]) for e in taught if e.get("kind") == "block"])
    upto = np.searchsorted(gc["t0"].to_numpy(), secs, side="right")
    cum = lambda m: np.concatenate([[0], np.cumsum(np.asarray(m, int))])[upto].tolist()
    gu, gs = gc["unk"].to_numpy(bool), gc["sal"].to_numpy(bool)
    counts = {"t": secs.tolist(), "packets": np.searchsorted(pt, secs, side="right").tolist(),
              "connections": upto.tolist(), "blocked": cum(gs), "to_analyst": cum(gu), "normal": cum(~gs & ~gu)}
    for role in ("normal", "newdev", "known", "unseen"):
        m = (gc["role"] == role).to_numpy()
        counts[f"{role}_conn"], counts[f"{role}_caught"] = cum(m), cum(m & (gu | gs))
    for kind in ("attack_trace", "unfamiliar", "known_blocked", "profiled", "analyst_blocked"):
        ti = np.sort([i["t"] for i in inc_list if i["kind"] == kind])
        counts[f"inc_{kind}"] = np.searchsorted(ti, secs, side="right").tolist()
    counts["inc_analyst"] = [a + b for a, b in zip(counts["inc_attack_trace"], counts["inc_unfamiliar"])]
    content = pk["tcp_len"].to_numpy() > 0          # yalnız içerikli paketler (bağlantı kuralıyla tutarlı; docstring)
    am_all = np.where(content, pk["alarm_margin"].to_numpy(float), np.nan)
    gm_all = np.where(content, pk["guard_margin"].to_numpy(float), np.nan)
    sig = {"t": secs.tolist(), "disagree_q95": [], "energy_q95": []}
    for s in secs:
        lo, hi = np.searchsorted(pt, s - 1.0, side="right"), np.searchsorted(pt, s, side="right")
        for k_, arr in (("disagree_q95", am_all), ("energy_q95", gm_all)):
            v = arr[lo:hi]
            v = v[np.isfinite(v)]
            sig[k_].append(round(float(np.quantile(v, 0.95)), 3) if len(v) else None)

    # rol başına bağlantı özeti (üst satırdaki üç gösterge ve kapanış ekranı)
    by_role = {}
    for role in ("normal", "newdev", "known", "unseen"):
        r = gc[gc["role"] == role]
        by_role[role] = {"connections": int(len(r)), "blocked": int(r["sal"].sum()), "to_analyst": int(r["unk"].sum()),
                         "caught": int((r["unk"] | r["sal"]).sum())}

    # ---- çizim için seyreltme (sayaçlar yukarıdaki tam sayılardan gelir): NORMAL dışı kararlar hep kalır
    keep = []
    for _, g in pk.groupby(["scene", "source_id"]):
        imp, rest = g[g["decision"] != "NORMAL"], g[g["decision"] == "NORMAL"]
        room = max(max_per_source_scene - len(imp), 0)
        if len(rest) > room:
            rest = rest.iloc[np.linspace(0, len(rest) - 1, room).astype(int)] if room else rest.iloc[0:0]
        keep.append(pd.concat([imp, rest]))
    tl = pd.concat(keep).sort_values("t", kind="stable")
    imp_c = [c for c in all_conn if c["to_analyst"]]
    rest_c = [c for c in all_conn if not c["to_analyst"]]
    if len(rest_c) > max_connections:
        rest_c = [rest_c[i] for i in np.linspace(0, len(rest_c) - 1, max_connections).astype(int)]
    connections = sorted(imp_c + rest_c, key=lambda c: c["t"])

    svc = device_services(gc, conn)
    devices = [{"source_id": int(r.id), "name": device_name(r.pcap), "role": r.role, "label": r.label,
                "record_seconds": round(float(span.get(r.id, 0.0)), 1), "services": svc.get(int(r.id), [])}
               for r in src.itertuples(index=False)]
    cols = ["t", "source_id", "frame", "decision", "pred_class", "alarm_margin", "guard_margin", "disagree", "tcp_len",
            "scene", "dissent_mask"]
    packets = {c: tl[c].round(3).tolist() if tl[c].dtype.kind == "f" else tl[c].tolist() for c in cols}
    for c in ("source_id", "frame", "tcp_len", "scene", "dissent_mask"):
        packets[c] = [int(x) for x in packets[c]]
    return _clean({"run": {"id": run[0], "scenario": run[1], "unseen_family": run[2], "known_classes": known,
                           "tau_alarm": run[4], "tau_guard": run[5], "n_packets": run[6], "members": MEMBERS,
                           "has_member_votes": bool(mask_col and (pk["dissent_mask"] >= 0).any())},
                   "window": window, "duration": total, "time_compressed": True, "scenes": scenes, "devices": devices,
                   "packets": packets, "connections": connections, "alerts": alerts,
                   "series": {"counts": counts, "signal": sig}, "by_role": by_role, "incidents": inc_list,
                   "incident_window": incident_window, "profile": taught,
                   "drift": {"series": drift, "window": DRIFT_WIN, "alert_hi": ALERT_HI, "novel_hi": NOVEL_HI,
                             "novel_source": "novel" if novel_col else "model_suphesi"}})


def _clean(o):
    """JSON'da NaN/sonsuz geçersizdir (tarayıcı ve FastAPI reddeder): None'a çevir; numpy türlerini Python'a."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _split(e):
    if not isinstance(e, str) or ":" not in e:
        return None, None
    ip, _, port = e.rpartition(":")
    return ip, (int(port) if port.isdigit() else None)


def service_sides(end_a, end_b):
    """(istemci IP, sunucu IP, hizmet kapısı): portu ≤ 49151 olan taraf sunucu; ikisi de öyleyse küçüğü (arayüzle aynı)."""
    ia, pa = _split(end_a)
    ib, pb = _split(end_b)
    if pa is None or pb is None:
        return ia, ib, None
    sa, sb = pa <= 49151, pb <= 49151
    a_srv = sa and (not sb or pa < pb)
    return (ib, ia, pa) if a_srv else (ia, ib, pb)


KIND_PRIORITY = {"attack_trace": 0, "unfamiliar": 1, "known_blocked": 2, "profiled": 3, "analyst_blocked": 4}


def incidents(gc, conn, al, role_of, window=60.0, taught=(), blocked=()):
    """Analiste giden (ve yalnız engellenen) bağlantılardan olaylar (README "olay (incident) düzeyi"; kural):
    anahtar = (kaynak, istemci IP, sunucu IP, hizmet kapısı); aynı anahtarlı bağlantılar KAYIT zamanına göre sıralanır,
    önceki bağlantının başlangıcından en fazla `window` sn sonra başlayan aynı olaya girer. Analist olayının kategorisi:
    bağlantılarından birinde SALDIRI kararlı paket varsa "attack_trace" (saldırı izi olan olay: kısmen otomatik durduruldu,
    kısmen tanınamadı), yoksa "unfamiliar" (saldırı izi olmayan tanımadık trafik; yeni cihaz olabilir); yalnız SALDIRI'lı
    bağlantılar "known_blocked" (otomatik durduruldu). Bilinen ve görülmemiş saldırılar sistemin gözünden AYRILAMAZ
    (Run 3: Password %73,5 SALDIRI + %26,4 ALARM; SQL_injection %67,7 + %32,3): ikisi de "attack_trace" olur.
    Gerçek etiket kullanılmaz. Temsilci: olaydaki en yüksek anlaşmazlık paylı analist bağlantısı.
    Alt tür (yalnız "unfamiliar", 04.12.2026): olayın hizmet kapısı (sunucu IP:port) ağın ilk normal döneminde (1. sahne,
    "Normal akış") görüldüyse "known_device" (bilinen cihazın tanımadık trafiği; karar "bu trafiği normal say"), görülmediyse
    "new_device" (profilde olmayan cihaz, yeni cihaz olabilir; karar "cihazı tanıt"). Kapı oltasının ön sürümü; tam port
    profili gelince onunla değiştirilir. conn_t: olayın bağlantılarının sunum zamanları (arayüz "şu ana kadar k / N" der).
    Tanıtılan cihazlar (TODO D, 09.12.2026; README plan): `taught` = [(sunucu, kapı, t_added)]. t > t_added ile başlayan
    "unfamiliar" olay aynı (sunucu, kapı)daysa kind = "profiled" (analiste gitmez, "profilde · otomatik kapandı").
    Saldırı izi olan olay profil yüzünden ASLA kapanmaz.
    Kaynağı engelle (TODO C, 09.12.2026): `blocked` = [(istemci IP, t_added)]. t > t_added ile başlayan analist olayı
    (saldırı izi olan ya da olmayan) aynı istemcidense kind = "analyst_blocked" ("kaynak engellendi"; gösterim, gerçek ağ
    kontrolü yok). Modelin kendisinin durdurduğu olaylar (known_blocked) değişmez."""
    c = gc.merge(conn, on=["source_id", "conn_key"], how="left")
    # ağın ilk normal döneminden (1. sahne) öğrenilen hizmet kapıları: kapı oltasının ön sürümü (docstring)
    prof = set()
    if "scene0" in gc.columns:
        for a, b in zip(c.loc[c["scene0"], "end_a"], c.loc[c["scene0"], "end_b"]):
            _, srv, port = service_sides(a, b)
            if port is not None:
                prof.add((srv, port))
    c = c[c["unk"] | c["sal"]].copy()
    if not len(c):
        return []
    sides = [service_sides(a, b) for a, b in zip(c["end_a"], c["end_b"])]
    c["client"], c["server"], c["port"] = [x[0] for x in sides], [x[1] for x in sides], [x[2] for x in sides]
    c["group"] = np.where(c["unk"], "analyst", "known")
    alert_of = {int(r.connection_id): r for r in al.itertuples(index=False)}
    out = []
    keys = ["group", "source_id", "client", "server", "port"]
    for k, g in c.sort_values("first_t").groupby(keys, dropna=False, sort=False):
        ft = g["first_t"].to_numpy(float)
        new = np.r_[True, np.diff(ft) > window]
        for part in np.split(np.arange(len(g)), np.where(new)[0][1:]):
            gg = g.iloc[part]
            if k[0] == "analyst":
                kind = "attack_trace" if (gg["n_saldiri"].fillna(0) > 0).any() else "unfamiliar"
            else:
                kind = "known_blocked"
            ids = [int(x) for x in gg["id"].dropna()]
            alerts = [alert_of[i] for i in ids if i in alert_of]
            rep = gg.sort_values("max_alarm_margin", ascending=False, na_position="last").iloc[0]
            rep_alert = alert_of.get(int(rep["id"])) if pd.notna(rep["id"]) else None
            st = sorted({a.status for a in alerts})
            sub = None
            port_k = None if pd.isna(k[4]) else int(k[4])
            t_start = float(gg["t0"].min())
            if kind in ("attack_trace", "unfamiliar") and any(ip == k[2] and t_start > ta for ip, ta in blocked):
                kind = "analyst_blocked"
            if kind == "unfamiliar" and any(sv == k[3] and pt_ == port_k and t_start > ta for sv, pt_, ta in taught):
                kind = "profiled"
            if kind == "unfamiliar":
                sub = "known_device" if (k[3], None if pd.isna(k[4]) else int(k[4])) in prof else "new_device"
            out.append({"kind": kind, "subkind": sub, "priority": KIND_PRIORITY[kind], "source_id": int(k[1]),
                        "conn_t": sorted(round(float(x), 3) for x in gg["t0"]),
                        "role": role_of.get(k[1]), "client": k[2], "server": k[3],
                        "port": None if pd.isna(k[4]) else int(k[4]),
                        "n_connections": int(len(gg)), "n_packets": int(gg["n_packets"].fillna(0).sum()),
                        "n_saldiri_packets": int(gg["n_saldiri"].fillna(0).sum()),
                        "t": round(float(gg["t0"].min()), 3), "t_last": round(float(gg["t0"].max()), 3),
                        "first_real": round(float(gg["first_t"].min()), 3),
                        "duration_real": round(float(gg["last_t"].max() - gg["first_t"].min()), 3),
                        "alert_ids": [int(a.id) for a in alerts], "rep_connection_id": None if pd.isna(rep["id"]) else int(rep["id"]),
                        "rep_alert_id": int(rep_alert.id) if rep_alert is not None else None,
                        "status": st[0] if len(st) == 1 else ("karisik" if st else None)})
    out.sort(key=lambda i: (i["t"], i["priority"]))
    for n, i in enumerate(out, 1):
        i["id"] = n
    return out


def profile_entries(db, run_id):
    """Analistin tanıttığı hizmetler (TODO D). Eski veritabanında tablo yoksa boş."""
    rows = None
    for sql in ("SELECT id, server, port, t_added, incident_id, kind FROM profile_entries WHERE run_id = ? ORDER BY t_added",
                "SELECT id, server, port, t_added, incident_id, NULL FROM profile_entries WHERE run_id = ? ORDER BY t_added"):
        try:   # ikincisi: kind sütunu eklenmeden önceki tablo
            rows = db.execute(sql, (run_id,)).fetchall()
            break
        except Exception:
            db.conn.rollback()
    if rows is None:
        return []
    return [{"id": r[0], "server": r[1], "port": None if r[2] is None else int(r[2]), "t_added": float(r[3]),
             "incident_id": r[4], "kind": r[5] or "profile"} for r in rows]


def add_profile(db, run_id, server, port, t_added, incident_id=None, kind="profile"):
    if kind not in ("profile", "block"):
        raise ValueError(f"geçersiz tür: {kind}")
    db.execute("INSERT INTO profile_entries (run_id, server, port, t_added, incident_id, kind) VALUES (?, ?, ?, ?, ?, ?)",
               (run_id, server, port, float(t_added), incident_id, kind))
    db.commit()
    return profile_entries(db, run_id)


def reset_run(db, run_id):
    """Prova için: oynatmanın bütün analist kararlarını ve tanıtılan cihazları sil (paketler ve model çıktısı kalır)."""
    db.execute("UPDATE alerts SET status = 'acik', analyst_note = NULL, updated_at = CURRENT_TIMESTAMP WHERE run_id = ?",
               (run_id,))
    try:
        db.execute("DELETE FROM profile_entries WHERE run_id = ?", (run_id,))
    except Exception:
        db.conn.rollback()
    db.commit()
    return {"run_id": run_id, "reset": True}


def device_services(gc, conn):
    """Topoloji için her kaynağın kullandığı hizmetler (sunucu, kapı) ve ilk görülme (sunum) zamanı; "in_profile" =
    hizmet ağın ilk normal döneminde (1. sahne) görüldü (olay alt türüyle aynı profil; kapı oltasının ön sürümü)."""
    c = gc.merge(conn, on=["source_id", "conn_key"], how="left")
    sides = [service_sides(a, b) for a, b in zip(c["end_a"], c["end_b"])]
    c["server"], c["port"] = [x[1] for x in sides], [x[2] for x in sides]
    c = c[c["port"].notna()]
    prof = set(zip(c.loc[c["scene0"], "server"], c.loc[c["scene0"], "port"].astype(int)))
    out = {}
    for (sid, srv, port), g in c.groupby(["source_id", "server", "port"]):
        out.setdefault(int(sid), []).append({"server": srv, "port": int(port), "t_first": round(float(g["t0"].min()), 3),
                                             "n_connections": int(len(g)), "in_profile": (srv, int(port)) in prof})
    for v in out.values():
        v.sort(key=lambda x: -x["n_connections"])
    return out


def set_alerts(db, alert_ids, status, note=None):
    """Olay kararı: olaydaki bütün uyarılara aynı durum."""
    if status not in STATUSES:
        raise ValueError(f"geçersiz durum: {status} (olabilecekler: {sorted(STATUSES)})")
    ids = [int(i) for i in alert_ids]
    if not ids:
        raise ValueError("uyarı yok")
    for i in ids:
        db.execute("UPDATE alerts SET status = ?, analyst_note = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                   (status, note, i))
    db.commit()
    return {"ids": ids, "status": status, "note": note}


def set_alert(db, alert_id, status, note=None):
    if status not in STATUSES:
        raise ValueError(f"geçersiz durum: {status} (olabilecekler: {sorted(STATUSES)})")
    cur = db.execute("UPDATE alerts SET status = ?, analyst_note = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                     (status, note, alert_id))
    db.commit()
    if getattr(cur, "rowcount", 1) == 0:
        raise KeyError(alert_id)
    return {"id": alert_id, "status": status, "note": note}
