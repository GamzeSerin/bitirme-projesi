"""Canlı demo, analist kartının açıklamaları (#15): XAI-2 (Shapley), XAI-3 (karşı-olgu) ve ikiz kontrolü (beş havuz).

Tezdeki araçlarla aynı yöntem, demo paketindeki modelle (yeniden eğitim yok):
  XAI-2  permütasyon Shapley değerleri (antitetik; xai_unknown_decision.permutation_shap ile aynı tanım). Taban: paketin
         background.npy'si (bilinen NORMAL eğitim trafiğinden 50 satır). Açıklanan skor uyarının sinyali: ALARM → üye
         anlaşmazlığı, KONTROL → enerji; eşiğe uzaklık biriminde (kalibrasyon IQR'si). Katkıların toplamı = paketin payı −
         tabanın ortalama payı. Pozitif katkı paketi şüpheye iter, negatif normale çeker.
  XAI-3  karşı-olgu: paketi NORMAL kararına döndüren en az değişiklik (tezdeki XAI-3 açgözlü araması, yön ters). Her adımda
         değişmemiş bir özellik, bilinen NORMAL eğitim trafiğindeki yüzdeliklerinden (%5 … %95; paketin grid.npy'si) birine
         çekilir; pay m = max(anlaşmazlık payı, enerji payı, saldırı payı) en çok düşen seçilir; m ≤ 0 ⇔ karar NORMAL.
         Saldırı payı = log P(en olası saldırı sınıfı) − log P(BENIGN). En fazla k_max adım.
  İkiz   vektörün beş olası eğitim havuzunun kaçında birebir eşi var (k/5; README "havuz belirsizliğinin etkisi").
         <paket>/<AİLE>/twin_refs/<kural>/twin_ref.npz. En yakın örnek kullanılmaz (ölçüt 3 sağlanmadı).

Açıklama JSON'u (alerts.explanation; arayüz bunu okur):
  {"packet": {"index", "decision", "t_rel"}, "signal": "anlasmazlik" | "enerji",
   "shap": [{"feature", "value", "contrib"}, ...en büyük 6], "shap_total", "shap_base",
   "counterfactual": {"steps": [{"feature", "from", "to"}], "reached_normal", "final_decision", "m_before", "m_after"},
   "twin": {"alert": {"k", "n", "labels"}, "cf": {"k", "n"} | yok}}
"""
import glob
import os

import numpy as np

import twin_reference_dnn_edgeiiot as tw


def _tabm_scores(model, X):
    from replay_dnn_edgeiiot import tabm_scores
    return tabm_scores(model, X)


class Explainer:
    def __init__(self, scen, k_max=6, n_perm=8, seed=42, batch=65536):
        self.scen, self.k_max, self.n_perm, self.batch = scen, k_max, n_perm, batch
        d = scen.dir
        self.features = list(scen.meta["features"])
        self.background = np.load(os.path.join(d, "background.npy")).astype(np.float32)
        grid = np.load(os.path.join(d, "grid.npy")).astype(np.float32)           # (10, M)
        self.grid = [np.unique(grid[:, j]) for j in range(grid.shape[1])]
        self.refs = {}
        for p in sorted(glob.glob(os.path.join(d, "twin_refs", "*", "twin_ref.npz"))):
            ref = tw.load_ref(os.path.dirname(p))
            if list(ref["features"]) != self.features or list(ref["known_classes"]) != list(scen.known):
                raise SystemExit(f"İkiz referansı bu modelle uyumsuz: {p}")
            self.refs[os.path.basename(os.path.dirname(p))] = ref
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    # ------------------------------------------------------------ skorlar
    def margins(self, X):
        """X (n, M) → anlaşmazlık payı, enerji payı, saldırı payı (n,) ve karar."""
        s, b = self.scen, self.scen.b
        out = {k: [] for k in ("ma", "me", "pa", "pred")}
        for i in range(0, len(X), self.batch):
            P, dis, en, _ = _tabm_scores(s.model, np.asarray(X[i:i + self.batch], np.float32))
            out["ma"].append((dis - s.tau_alarm) / s.iqr["disagree"])
            out["me"].append((en - s.tau_guard) / s.iqr["energy"])
            logp = np.log(np.clip(P, 1e-12, 1.0))
            att = np.delete(logp, b, axis=1).max(axis=1)
            out["pa"].append(att - logp[:, b])
            out["pred"].append(P.argmax(1))
        self.calls += len(X)
        return {k: np.concatenate(v) for k, v in out.items()}

    def decision(self, sc):
        alarm = sc["ma"] > 0
        benign = sc["pred"] == self.scen.b
        guard = ~alarm & benign & (sc["me"] > 0)
        return np.where(alarm, "ALARM", np.where(guard, "KONTROL", np.where(benign, "NORMAL", "SALDIRI")))

    @staticmethod
    def m_normal(sc):
        """≤ 0 ⇔ NORMAL (alarm yok, enerji eşik altı, BENIGN en olası)."""
        return np.maximum(np.maximum(sc["ma"], sc["me"]), sc["pa"])

    # ------------------------------------------------------------ XAI-2
    def shap(self, x, key):
        """Permütasyon Shapley (antitetik), açıklanan pay: key = 'ma' ya da 'me'. (M,)"""
        M, B = len(x), len(self.background)
        perms = []
        for _ in range(max(1, self.n_perm // 2)):
            p = self.rng.permutation(M)
            perms += [p, p[::-1]]
        Z = np.repeat(self.background[None, None, :, :], M + 1, axis=1).repeat(len(perms), axis=0)
        for pi, p in enumerate(perms):
            for j in range(1, M + 1):
                Z[pi, j:, :, p[j - 1]] = x[p[j - 1]]
        v = self.margins(Z.reshape(-1, M))[key].reshape(len(perms), M + 1, B).mean(2)
        phi = np.zeros(M)
        for pi, p in enumerate(perms):
            phi[p] += np.diff(v[pi])
        return phi / len(perms), float(v[:, 0].mean()), float(v[:, -1].mean())

    # ------------------------------------------------------------ XAI-3
    def counterfactual(self, x):
        cur = np.asarray(x, np.float32).copy()
        sc0 = self.margins(cur[None])
        m_cur = m0 = float(self.m_normal(sc0)[0])
        steps, free = [], np.ones(len(cur), bool)
        if m0 > 0:
            for _ in range(self.k_max):
                cand = [(j, v) for j in np.where(free)[0] for v in self.grid[j] if v != cur[j]]
                if not cand:
                    break
                Z = np.repeat(cur[None], len(cand), 0)
                for r, (j, v) in enumerate(cand):
                    Z[r, j] = v
                m = self.m_normal(self.margins(Z))
                best = int(np.argmin(m))
                if m[best] >= m_cur:
                    break
                j, v = cand[best]
                steps.append({"feature": self.features[j], "from": float(cur[j]), "to": float(v)})
                cur[j], free[j], m_cur = v, False, float(m[best])
                if m_cur <= 0:
                    break
        final = str(self.decision(self.margins(cur[None]))[0])
        return {"steps": steps, "reached_normal": final == "NORMAL", "final_decision": final,
                "m_before": round(m0, 3), "m_after": round(m_cur, 3)}, cur

    # ------------------------------------------------------------ ikiz (beş havuz)
    def twin(self, X):
        """X (n, M) → her satır için {'k', 'n', 'labels'}: kaç havuzda birebir eşi var, eşlerin etiketleri."""
        X = np.asarray(X, np.float32)
        if not self.refs:
            return [None] * len(X)
        h = tw.row_hash(X)
        out = [{"k": 0, "n": len(self.refs), "labels": {}} for _ in range(len(X))]
        for ref in self.refs.values():
            pos = np.minimum(np.searchsorted(ref["hash"], h), len(ref["hash"]) - 1)
            hit = ref["hash"][pos] == h
            for i in np.where(hit)[0]:
                out[i]["k"] += 1
                lab = str(ref["known_classes"][ref["label"][pos[i]]])
                out[i]["labels"][lab] = out[i]["labels"].get(lab, 0) + 1
        return out

    # ------------------------------------------------------------ hepsi
    def explain(self, x, decision, twin_cf=False, top=6):
        x = np.asarray(x, np.float32)
        key = "ma" if decision == "ALARM" else "me"
        phi, base, total = self.shap(x, key)
        order = np.argsort(-np.abs(phi))[:top]
        cf, xcf = self.counterfactual(x)
        tws = self.twin(np.stack([x, xcf]))
        ex = {"signal": "anlasmazlik" if key == "ma" else "enerji",
              "shap": [{"feature": self.features[j], "value": float(x[j]), "contrib": round(float(phi[j]), 4)}
                       for j in order],
              "shap_base": round(base, 3), "shap_total": round(total, 3), "counterfactual": cf,
              "twin": {"alert": tws[0]}}
        if twin_cf and cf["steps"]:
            ex["twin"]["cf"] = {"k": tws[1]["k"], "n": tws[1]["n"]} if tws[1] else None
        return ex
