"""Havuz teşhisi (04.12.2026): 29.10 demo paketinin (demo_bundle_usage) kullanım verisi havuzu bugün neden yeniden
kurulamıyor?

Bulgu: aynı CSV, aynı kod (usage_data_dnn_edgeiiot.py, 47a25f4) ve aynı sürümlerle (pandas 2.3.3, numpy 2.1.3, sklearn 1.6.1)
havuz 353.159 satır çıkıyor; paket 352.270. Ham, atılan ve yeniden etiketlenen satır TOPLAMI aynı; ince etiket sayıları ve
yeniden etiketleme yönleri farklı -> fark, en sık iki etiketi eşit olan vektörlerde kazanan etiketin seçimi (beraberlik).
Paket dosyaları 29.10 13:03 UTC (16:03 TSİ) tarihli, usage_data commit'i 18:20 TSİ: paket büyük olasılıkla dosyanın
commit'ten önceki bir ara sürümüyle üretildi.
Yöntem: veri bir kez okunur; aday beraberlik kurallarının (usage_data.majority, TIES) her biriyle havuz kurulur ve paketin
meta.json'ındaki parmak izine (outputs/dnn_edgeiiot/demo/bundle_usage_data_stats_2910.json) karşılaştırılır: yeniden
etiketlenen, ilk 20 etiket geçişi, ince etiket sayıları, örneklem satırı, tekil vektör. Hepsi tutan TEK kural varsa paketin
havuzu odur; --build ile ikiz referansı o kuralla üretilir (twin_reference_dnn_edgeiiot.build).
Hiçbiri tutmazsa: 2. adım (iki havuz farkının ikiz kontrolüne etkisi ölçülür), yeniden eğitim yalnız o da tutmazsa.

Kaggle (Edge-IIoTset ekli, GPU gerekmez):
  python src/demo/usage_pool_diagnose_dnn_edgeiiot.py --data-file <DNN-EdgeIIoT-dataset.csv> --build
  ... --build-rules WEB   (2. adım: her kuralın WEB referansı; twin_ref_rules.zip → Mac'te twin_sensitivity_dnn_edgeiiot.py)
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

import usage_data_dnn_edgeiiot as ud

TARGET = "outputs/dnn_edgeiiot/demo/bundle_usage_data_stats_2910.json"
KEYS = ["rows_relabelled", "relabelled_from_to", "fine_label_counts", "rows_after_sampling", "unique_vectors_C_in_sample"]


def compare(st, tg):
    out = {}
    for k in KEYS:
        a, b = st.get(k), tg.get(k)
        if isinstance(b, dict):
            diff = {kk: [a.get(kk), b.get(kk)] for kk in sorted(set(a) | set(b)) if a.get(kk) != b.get(kk)}
            out[k] = {"match": not diff, "diff_ours_vs_bundle": diff}
        else:
            out[k] = {"match": a == b, "ours": a, "bundle": b}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-file", required=True)
    p.add_argument("--cap", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--build", action="store_true", help="tek kural tutarsa ikiz referansını onunla üret")
    p.add_argument("--build-rules", default=None,
                   help="her beraberlik kuralıyla bu ailelerin ikiz referansı (ör. WEB): twin_ref_rules/<kural>/<AİLE>/ "
                        "(README: havuz belirsizliğinin etkisi)")
    p.add_argument("--out", default="outputs/dnn_edgeiiot/demo/usage_pool_diagnose.json")
    a = p.parse_args()
    import sklearn
    env = {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}
    print("Ortam:", env)
    tg = json.load(open(TARGET, encoding="utf-8"))["data_stats"]
    X, lab, h, colsC, stats = ud.prepare(a.data_file)
    base = {k: stats[k] for k in ("rows_raw", "rows_misaligned_dropped", "rows_after_nan_inf")}
    res = {"env": env, "same_before_relabel": {k: [v, tg.get(k)] for k, v in base.items()}, "rules": {}}
    print("Yeniden etiketlemeden önce (bizim, paket):", res["same_before_relabel"])
    import twin_reference_dnn_edgeiiot as tw
    rules_dir = "outputs/dnn_edgeiiot/demo/twin_ref_rules"
    if a.build_rules:
        shutil.rmtree(rules_dir, ignore_errors=True)
    for tie in ud.TIES:
        Xp, fine, cat, st = ud.relabel_and_sample(X, lab, h, colsC, stats, a.cap, a.seed, tie)
        if a.build_rules:
            tw.build_from_pool(Xp, fine, cat, st, a.build_rules.split(","), a.seed,
                               out_dir=os.path.join(rules_dir, tie))
        c = compare(st, tg)
        ok = all(v["match"] for v in c.values())
        res["rules"][tie] = {"all_match": ok, **c}
        print(f"  {tie:13s} tümü tutuyor: {ok}  | " + ", ".join(f"{k} {'✓' if v['match'] else '✗'}" for k, v in c.items())
              + f"  | örneklem {st['rows_after_sampling']}, tekil {st['unique_vectors_C_in_sample']}")
    hits = [t for t, r in res["rules"].items() if r["all_match"]]
    res["matching_rules"] = hits
    print("Tutan kural(lar):", hits or "YOK")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print("Yazıldı:", a.out)
    if a.build_rules:
        z = shutil.make_archive(rules_dir, "zip", rules_dir)
        print(f"Kural başına ikiz referansları: {z} ({os.path.getsize(z) / 1e6:.1f} MB)")
    if a.build and len(hits) == 1:
        od = "outputs/dnn_edgeiiot/demo/twin_ref"
        shutil.rmtree(od, ignore_errors=True)
        tw.build(a.data_file, "WEB,BRUTEFORCE,RECON,DDOS,MALWARE".split(","), a.cap, a.seed, out_dir=od, tie=hits[0])
        z = shutil.make_archive(od, "zip", od)
        print(f"İkiz referansı ({hits[0]} kuralıyla): {z}")
    elif a.build:
        print("İkiz referansı ÜRETİLMEDİ (tutan kural tek değil).")


if __name__ == "__main__":
    main()
