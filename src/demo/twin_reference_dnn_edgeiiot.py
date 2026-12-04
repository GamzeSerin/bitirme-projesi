"""Canlı demo, XAI-3 ikiz kontrolü için referans (Edge-IIoTset, kullanım modeli). Kaggle'da bir kez çalışır.

Soru: analiste gelen bir paketin 32 özellikli vektörü, o senaryonun modelinin EĞİTİM satırlarında bire bir var mı? Varsa
hangi etiketle, kaç kez? Yoksa en yakın eğitim örneği ne kadar uzakta ve etiketi ne?
Mac'te veri seti yok; bu yüzden eğitim havuzunun özeti burada çıkarılır ve demo paketine eklenir:
  demo_bundle_usage/<AİLE>/twin_ref.npz

Eğitim havuzu export_bundle_dnn_edgeiiot.py --usage-data ile BİREBİR aynı yoldan kurulur: load_usage_data(cap 40000,
tohum 42) → koşul C → float32 → train_test_split(test 0,2, stratify ince etiket, tohum 42) → ailenin kategorileri çıkarılır →
train_test_split(kalibrasyon 0,1, tohum 42) → fit kısmı (modelin gördüğü satırlar). Kalibrasyon ve test satırları referansa
GİRMEZ (model onları görmedi).
Denetim: npz'ye veri istatistikleri (data_stats) ve fit satır sayısı yazılır; Mac'te meta.json'daki data_stats ile
karşılaştırılır (check_bundle). Tutmuyorsa referans başka bir havuzdan demektir, kullanılmaz.

npz içeriği (aile başına):
  hash          tekil vektörlerin özeti (uint64, sıralı; pandas hash_pandas_object, float32, index=False; usage_data ile aynı)
  label         her tekil vektörün eğitimdeki çoğunluk etiketi (bilinen sınıf indeksi, meta.json known_classes sırası)
  count         kaç eğitim satırında geçtiği
  n_labels      kaç farklı etiketle geçtiği (kullanım verisi çoğunluk etiketi verdiği için 1 olmalı)
  sample_X / sample_y   en yakın örnek araması için her bilinen sınıftan en fazla --n-sample satır (tekil vektörler)
  scale         özellik başına fit kısmındaki IQR (0 ise 1); uzaklık = ölçeklenmiş farkların ortalama mutlak değeri
  features, known_classes, data_stats (JSON), n_fit
Ham veri satırı DIŞARI ÇIKMAZ yalnız özetler ve örneklem; dosya GitHub'a girmez (*.npz, *.zip gitignore'da).

YENİDEN ÜRETİLEBİLİRLİK (04.12.2026): havuz pandas sürümüne bağlı (usage_data docstring'i). 29.10 paketinin havuzu için
Kaggle'da pandas 2.3.3 / numpy 2.1.3 sabitlenir; check_bundle tutmazsa referans kullanılmaz.
Yeniden eğitim olursa: referans paketle AYNI çalıştırmada üretilir; export_bundle_dnn_edgeiiot.py --usage-data her
ailenin klasörüne twin_ref.npz'yi modelin fit satırlarından yazar (make_ref). Ayrı yeniden kurulum (aşağıdaki main) yalnız
ortam birebir aynıysa tutar: 04.12'de Kaggle'ın pandas'ı değiştiği için kullanım verisindeki etiket beraberlikleri farklı
bozuldu ve havuz 29.10 paketininkinden ayrıştı (check_bundle yakaladı); beraberlik kuralı artık kararlı.

Ayrı kurulum (Kaggle, Edge-IIoTset ekli):
  python src/demo/twin_reference_dnn_edgeiiot.py --data-file <DNN-EdgeIIoT-dataset.csv>
  → outputs/dnn_edgeiiot/demo/twin_ref/<AİLE>/twin_ref.npz ve twin_ref.zip (zip'i bundle klasörüne açınca yerine oturur)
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


def row_hash(X):
    """Satır özeti (uint64). usage_data_dnn_edgeiiot ile aynı: float32 değerler, sütun adları ve indeks dahil değil."""
    return pd.util.hash_pandas_object(pd.DataFrame(np.asarray(X, dtype=np.float32)), index=False).to_numpy(np.uint64)


def make_ref(Xf, y, known, cols, stats_json, n_sample=4000, seed=42):
    """Modelin fit satırları (Xf float32, y bilinen sınıf indeksi) → twin_ref.npz içeriği (docstring)."""
    Xf = np.asarray(Xf, np.float32)
    y = np.asarray(y, np.int16)
    h = row_hash(Xf)
    df = pd.DataFrame({"h": h, "y": y})
    cnt = df.value_counts().reset_index(name="n").sort_values(["h", "n", "y"], ascending=[True, False, True],
                                                               kind="mergesort")
    nlab = cnt.groupby("h")["y"].nunique()
    top = cnt.drop_duplicates("h").set_index("h")
    tot = df.groupby("h").size()
    uh = np.sort(top.index.to_numpy(np.uint64))
    rng = np.random.default_rng(seed)
    first = pd.Series(np.arange(len(h))).groupby(h).first().reindex(uh).to_numpy()
    sx, sy = [], []
    for k in range(len(known)):
        ix = first[y[first] == k]
        if len(ix) > n_sample:
            ix = rng.choice(ix, n_sample, replace=False)
        sx.append(Xf[ix]), sy.append(np.full(len(ix), k, np.int16))
    q75, q25 = np.percentile(Xf, [75, 25], axis=0)
    scale = np.where((q75 - q25) > 0, q75 - q25, 1.0).astype(np.float32)
    return dict(hash=uh, label=top.loc[uh, "y"].to_numpy(np.int16), count=tot.reindex(uh).to_numpy(np.int32),
                n_labels=nlab.reindex(uh).to_numpy(np.int16), sample_X=np.concatenate(sx), sample_y=np.concatenate(sy),
                scale=scale, features=np.array(cols), known_classes=np.array(known),
                data_stats=np.array(stats_json), n_fit=np.array(len(Xf)))


def build(data_file, families, cap=40000, seed=42, condition="C_seq_ack_yok", n_sample=4000, out_dir=None,
          tie="value_counts"):
    from usage_data_dnn_edgeiiot import load_usage_data
    X, fine, category, data_stats = load_usage_data(data_file, cap, seed, tie=tie)
    return build_from_pool(X, fine, category, data_stats, families, seed, condition, n_sample, out_dir)


def build_from_pool(X, fine, category, data_stats, families, seed=42, condition="C_seq_ack_yok", n_sample=4000,
                    out_dir=None):
    """Kurulmuş kullanım havuzundan (load_usage_data çıktısı) aile başına twin_ref (export_bundle ile aynı bölme)."""
    import sklearn
    from sklearn.model_selection import train_test_split

    from common import open_set_registry as registry
    from common.taxonomy import COMMON_CLASSES

    env = {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}
    print(f"Ortam: {env} (29.10 paketi: pandas 2.3.3, numpy 2.1.3)")
    spec = registry.get("dnn_edgeiiot")
    X, _ = registry.apply_condition(X, spec, condition)
    X = X.astype(np.float32)
    cols = list(X.columns)
    cats = set(category)
    present = [c for c in COMMON_CLASSES if c in cats] + sorted(cats - set(COMMON_CLASSES))
    idx_tr, _ = train_test_split(np.arange(len(category)), test_size=0.2, stratify=fine, random_state=seed)
    stats_json = json.dumps({k: v for k, v in data_stats.items() if k != "dropped_columns"}, ensure_ascii=False)
    out = {}
    for fam in families:
        fam_cats = spec["families"][fam]
        known = [c for c in present if c not in fam_cats]
        tr = idx_tr[~np.isin(category[idx_tr], fam_cats)]
        tr_fit, _ = train_test_split(tr, test_size=0.1, stratify=fine[tr], random_state=seed)
        Xf = X.iloc[tr_fit].to_numpy(np.float32)
        y = np.array([known.index(c) for c in category[tr_fit]], dtype=np.int16)
        res = make_ref(Xf, y, known, cols, stats_json, n_sample, seed)
        res["env"] = np.array(json.dumps(env))
        out[fam] = res
        if out_dir:
            d = os.path.join(out_dir, fam)
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(os.path.join(d, "twin_ref.npz"), **res)
        print(f"[{fam}] fit {len(tr_fit)} satır, tekil vektör {len(res['hash'])}, örneklem {len(res['sample_y'])}; "
              f"bilinen {known}")
    return out


# ---------------------------------------------------------------- Mac tarafı (replay)
def load_ref(bundle_family_dir):
    p = os.path.join(bundle_family_dir, "twin_ref.npz")
    return dict(np.load(p, allow_pickle=False)) if os.path.exists(p) else None


def check_bundle(ref, meta):
    """Referans bu modelin eğitim havuzundan mı? (özellik sırası, bilinen sınıflar, veri istatistikleri)."""
    if ref is None:
        return False, "twin_ref.npz yok"
    if list(ref["features"]) != list(meta["features"]):
        return False, "özellik sırası farklı"
    if list(ref["known_classes"]) != list(meta["known_classes"]):
        return False, "bilinen sınıflar farklı"
    st, ms = json.loads(str(ref["data_stats"])), meta.get("data_stats", {})
    for k in ("rows_raw", "rows_after_sampling", "unique_vectors_C_in_sample"):
        if k in ms and st.get(k) != ms[k]:
            return False, f"veri istatistiği farklı ({k}: {st.get(k)} ≠ {ms[k]})"
    return True, "tamam"


def lookup(ref, X):
    """X (n, M) → her satır için ikiz bilgisi: found, label (sınıf adı), count, nearest_label, nearest_distance."""
    X = np.asarray(X, np.float32)
    h = row_hash(X)
    pos = np.searchsorted(ref["hash"], h)
    pos = np.minimum(pos, len(ref["hash"]) - 1)
    found = ref["hash"][pos] == h
    names = ref["known_classes"]
    out = []
    S, sy, sc = ref["sample_X"], ref["sample_y"], ref["scale"]
    for i in range(len(X)):
        d = np.abs((S - X[i]) / sc).mean(axis=1)
        j = int(d.argmin())
        r = {"found": bool(found[i]), "nearest_label": str(names[sy[j]]), "nearest_distance": round(float(d[j]), 4)}
        if found[i]:
            r.update(label=str(names[ref["label"][pos[i]]]), count=int(ref["count"][pos[i]]),
                     n_labels=int(ref["n_labels"][pos[i]]))
        out.append(r)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-file", required=True)
    p.add_argument("--families", default="WEB,BRUTEFORCE,RECON,DDOS,MALWARE")
    p.add_argument("--cap", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--condition", default="C_seq_ack_yok")
    p.add_argument("--n-sample", type=int, default=4000)
    p.add_argument("--out-dir", default="outputs/dnn_edgeiiot/demo/twin_ref")
    p.add_argument("--tie", default="value_counts", help="usage_data_dnn_edgeiiot.majority (havuz teşhisi)")
    a = p.parse_args()
    build(a.data_file, a.families.split(","), a.cap, a.seed, a.condition, a.n_sample, a.out_dir, a.tie)
    z = shutil.make_archive(a.out_dir, "zip", a.out_dir)
    print(f"Arşiv: {z} ({os.path.getsize(z) / 1e6:.1f} MB); demo_bundle_usage/ içine açın (<AİLE>/twin_ref.npz)")


if __name__ == "__main__":
    main()
