"""Canlı demo, 5. adım: web arayüzü sunucusu (FastAPI). Veritabanından okur, sahneli zaman çizelgesini tarayıcıya verir.

Çalıştırma (yerel bilgisayar; .env'de DATABASE_URL, önce replay ... --db ile en az bir oynatma kaydedilmiş olmalı):
  pip install -r src/demo/requirements-demo.txt
  uvicorn src.demo.web.app_dnn_edgeiiot:app --port 8000      (depo kökünden)
  ya da: python src/demo/web/app_dnn_edgeiiot.py --port 8000
  tarayıcı: http://localhost:8000          (?run=<id> ile belirli bir oynatma; verilmezse en sonuncusu)

Uç noktalar:
  GET  /api/runs                         kayıtlı oynatmalar (en yeni önce)
  GET  /api/runs/{id}/timeline           sahneli zaman çizelgesi (timeline_dnn_edgeiiot.timeline); ?window=30&newdev=modbus
  POST /api/alerts/{id}                  analist kararı {"status": ..., "note": ...} → alerts tablosu
  POST /api/alerts/bulk                  olay kararı {"ids": [...], "status": ..., "note": ...} (olaydaki bütün uyarılar)
  POST /api/runs/{id}/profile            cihazı tanıt {"server", "port", "t", "incident_id"} → profile_entries (TODO D);
                                         kaynağı engelle: aynı uç, "kind": "block", "server" = istemci IP (TODO C)
  POST /api/runs/{id}/reset              prova: bütün kararlar "açık", tanıtılan cihazlar silinir
Arayüz (static/index.html, 04.12.2026): Simurg kimliği, 1920×1080 sahne (pencereye ölçeklenir), sekiz bölüm: üst şerit,
sayaçlar, ağ haritası, konsey halkası, sapma zaman çizgisi, olay kaydı, analist kartı (XAI-1/2/3), kapanış ekranı.
Derleme adımı yok (tek dosya; React/npm gerekmez); fontlar Google Fonts'tan, çevrimdışıysa sistem fontları.
Kurallar timeline_dnn_edgeiiot.py'nin docstring'inde (sahneler, kayma göstergesi, durum değerleri). Sunucu yalnız
localhost'ta dinler (varsayılan 127.0.0.1); veritabanı adresi ve şifresi tarayıcıya gönderilmez.
"""

import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import db_dnn_edgeiiot as dbm  # noqa: E402
import timeline_dnn_edgeiiot as tlm  # noqa: E402

app = FastAPI(title="Simurg demo")
_lock = threading.Lock()   # tek bağlantı; istekler sırayla
_db = None


def db():
    global _db
    if _db is None:
        _db = dbm.DB(dbm.database_url())
    return _db


class Verdict(BaseModel):
    status: str
    note: str | None = None


@app.get("/")
def index():
    # önbellek yok: tarayıcı (özellikle Safari) eski arayüzü göstermesin
    return FileResponse(os.path.join(HERE, "static", "index.html"), headers={"Cache-Control": "no-store"})


@app.get("/api/runs")
def runs():
    with _lock:
        return tlm.list_runs(db())


@app.get("/api/runs/{run_id}/timeline")
def timeline(run_id: int, window: float = 30.0, newdev: str = "modbus"):
    with _lock:
        try:
            return tlm.timeline(db(), run_id, window=window, newdev_pattern=newdev)
        except KeyError:
            raise HTTPException(404, f"oynatma yok: {run_id}")


class BulkVerdict(BaseModel):
    ids: list[int]
    status: str
    note: str | None = None


@app.post("/api/alerts/bulk")
def verdict_bulk(v: BulkVerdict):
    """Olay kararı: olaydaki bütün uyarılara aynı durum (timeline_dnn_edgeiiot.set_alerts)."""
    with _lock:
        try:
            return tlm.set_alerts(db(), v.ids, v.status, v.note)
        except ValueError as e:
            raise HTTPException(400, str(e))


class ProfileAdd(BaseModel):
    server: str
    port: int | None = None
    t: float
    incident_id: int | None = None
    kind: str = "profile"   # "profile" (cihazı tanıt) / "block" (kaynağı engelle; server = istemci IP)


@app.post("/api/runs/{run_id}/profile")
def profile_add(run_id: int, v: ProfileAdd):
    with _lock:
        dbm.init(db())   # eski veritabanında profile_entries tablosu / kind sütunu yoksa oluştur
        try:
            return tlm.add_profile(db(), run_id, v.server, v.port, v.t, v.incident_id, v.kind)
        except ValueError as e:
            raise HTTPException(400, str(e))


@app.post("/api/runs/{run_id}/reset")
def reset(run_id: int):
    with _lock:
        return tlm.reset_run(db(), run_id)


@app.post("/api/alerts/{alert_id}")
def verdict(alert_id: int, v: Verdict):
    with _lock:
        try:
            return tlm.set_alert(db(), alert_id, v.status, v.note)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except KeyError:
            raise HTTPException(404, f"uyarı yok: {alert_id}")


if __name__ == "__main__":
    import argparse

    import uvicorn
    p = argparse.ArgumentParser(description="Simurg demo arayüzü")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    print(f"Veritabanı: {dbm.safe_url(dbm.database_url())}\nArayüz: http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port)
