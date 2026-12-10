# dnn_edgeiiot: Edge-IIoTset (Kişi 3)

- Kaynak (resmî, yazar hesabı): https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot
- Kullanılan dosya: `Edge-IIoTset dataset/Selected dataset for ML and DL/DNN-EdgeIIoT-dataset.csv` (1,22 GB, 2.219.201 satır, 63 sütun). Arşivin geri kalanı (PCAP'ler, ham CSV'ler, ML dosyası) kullanılmaz.
- Lisans: CC BY-NC-SA 4.0 (akademik kullanım serbest, atıf zorunlu). Dosya Git'e girmez.
- Atıf: M. A. Ferrag, O. Friha, D. Hamouda, L. Maglaras, H. Janicke, "Edge-IIoTset: A New Comprehensive Realistic Cyber Security Dataset of IoT and IIoT Applications for Centralized and Federated Learning," *IEEE Access*, 2022. doi:10.1109/ACCESS.2022.3165809
- Çalışma ortamı: Kaggle Notebooks. Veri not defterine girdi olarak bağlanır, indirilmez (`notebooks/dnn_edgeiiot_kaggle.ipynb`).

Ortam: endüstriyel / edge IoT test düzeneği (7 katman, 10'dan fazla sensör türü, Modbus TCP, MQTT). Satırlar **paket düzeyinde**dir (CICIoT2023 pencere/akış düzeyindedir); bu yüzden özellikler diğer veri setleriyle eşleşmez.

## Etiketler ve ortak kategoriler

| Ortak kategori | Edge-IIoTset etiketleri | Ham satır |
| --- | --- | --- |
| BENIGN | Normal | 1.615.643 |
| DDOS | DDoS_UDP, DDoS_ICMP, DDoS_TCP, DDoS_HTTP | 337.977 |
| WEB | SQL_injection, Uploading, XSS | 104.752 |
| RECON | Vulnerability_scanner, Port_Scanning, Fingerprinting | 73.675 |
| BRUTEFORCE | Password | 50.153 |
| MALWARE | Backdoor, Ransomware | 35.787 |
| SPOOFING | MITM | 1.214 |

Eşleme `src/common/taxonomy.py` içindeki `EDGEIIOT_MAP`'tedir. Not: CICIoT2023'te `BACKDOOR_MALWARE` resmi gruplamada WEB'e gider; Edge-IIoTset'te Backdoor makaledeki "Malware" tehdidine ait olduğu için MALWARE'e eşlendi.

## Veri denetimi (18.10.2026, Aşama 0 not defteri)

**1. Kimlik, zaman ve ham içerik sütunları atılır.** 19 metin sütunu: `frame.time`, IP adresleri (`ip.src_host`, `ip.dst_host`, `arp.*.proto_ipv4`), ham içerik (`tcp.payload`, `http.file_data`, `http.request.full_uri`, `http.request.uri.query`, `tcp.options`, `mqtt.msg`), `tcp.srcport` ve az değerli kategorik alanlar (`http.request.method`, `mqtt.protoname`, `mqtt.topic` vb.). 4 sütun sabit (`icmp.unused`, `http.tls_port`, `dns.qry.type`, `mqtt.msg_decoded_as`).

**2. Sayısal ama kimlik gibi davranan 4 sütun atılır:** `tcp.ack_raw` (ham onay numarası, her bağlantıda rastgele başlar), `tcp.checksum`, `icmp.checksum`, `udp.stream` (kayıt içindeki akış numarası). Kalan: **34 özellik**.

**3. Tek-özellik sızıntı testi** (derinlik 8 karar ağacı, sınıf başına 5.000 satır): tek başına en güçlü özellik `tcp.seq` (macro-F1 0,425), ardından `tcp.ack` 0,421, `tcp.dstport` 0,388, `tcp.len` 0,371; tüm özellikler birlikte 0,538. CICIoT2023'teki `IAT` gibi tek başına sınıfı ele veren bir sütun yok. `tcp.dstport`, `udp.port`, `tcp.seq`, `tcp.ack` kısayol adayı: ablation `--drop-features tcp.dstport,udp.port,tcp.seq,tcp.ack`.

**4-5. Tekrarlar ve etiket çakışması: satır muhasebesi** (19.10.2026'da netleştirildi)

Tanımlar (hepsi 34 özellik üzerinden):
- **Tekrar:** özellikleri VE etiketi birebir aynı olan satırın ikinci ve sonraki kopyaları. Bunlar hatalı kayıt olmak zorunda değildir; sel saldırılarında aynı başlığa sahip binlerce meşru paket vardır. Silinme nedeni: aynı vektörün kopyaları hem eğitime hem teste düşüp skoru şişirmesin.
- **Etiket çakışması:** aynı özellik vektörünün birden fazla farklı ince etiketle görünmesi. Model bu satırları ayırt edemez; etiketler paket bazında değil kayıt dosyası bazında verildiği için saldırı kayıtlarına karışan sıradan paketler saldırı etiketi almıştır. Çakışan grubun tüm satırları atılır (`--drop-conflicts`).

Sayılar işlem sırasına bağlıdır; iki sıra da aynı veri üzerinde doğrudur:

| Sıra | Adım | Kalan satır | Atılan |
| --- | --- | --- | --- |
| Asıl deney (`model_dnn_edgeiiot.py`) | Ham | 2.219.201 | |
| | Tekrarlar silindi | 688.640 | 1.530.561 (**%69,0**) |
| | Çakışan satırlar atıldı | 675.675 | 12.965 (%1,9) |
| Aşama 0 not defteri | Ham | 2.219.201 | |
| | Çakışan satırlar atıldı (kopyalar dahil sayıldı) | 2.022.583 | 196.618 |
| | Tekrarlar silindi | 675.656 | 1.346.927 (ham verinin %60,7'si) |

Raporlanacak tekrar oranı asıl deneydeki **%69,0**'dır. Aşama 0'daki "%61", çakışmalar önce atıldığı için daha düşük çıkmıştır. 196.618 ile 12.965 aynı olguyu iki farklı sırada sayar: ilki her kopyayı ayrı sayar, ikincisi tekrarlar silindikten sonraki tekil satırları (iki sıranın sonunda kalan satır sayısı 19 satır farkla aynıdır).

Kimlik gibi davranan 4 sütun (38 özellik) varken çakışma (tekrarlar silinmeden) yalnızca 21.486 satırdı: o sütunlar modelin ayırt edilemeyen paketleri "ezberlemesini" sağlıyordu.

Hangi etiketler çakışıyor, sıraya göre değişir:
- **Kopyalar dahil sayılınca (Aşama 0)** en çok MITM etkileniyor (1.214 satırın 821'i): ARP paketleri normal ARP trafiğinden ayırt edilemiyor.
- **Tekil satırlar sayılınca (asıl deney, 12.965 satır):** Password 3.273, Normal 2.751, Uploading 1.990, SQL_injection 1.716, XSS 1.152, DDoS_HTTP 985, Ransomware 579, Vulnerability_scanner 430; MITM yalnızca 1. Yani tekil düzeyde çakışma çoğunlukla HTTP/TCP tabanlı saldırılarla normal trafik arasında: aynı bağlantıdaki el sıkışma ve onay paketleri saldırıya özgü değil.

**6. Temizlik sonrası nadir sınıflar:** MITM 357, Fingerprinting 181 satır.

**7. Sütunları kaymış satırlar: DDoS_UDP ve MITM (19.10.2026).** Bu iki saldırının satırlarında sütunlar kaymış:
- **DDoS_UDP:** `frame.time`'da saldırganın (sahte) IP'si, `ip.src_host`'ta hedef IP, `ip.dst_host`'ta 0 var; UDP flood portu `udp.port` yerine `tcp.srcport`'ta. En azından baştaki sütunlar bir sola kaymış.
- **MITM (ARP zehirleme):** `frame.time`'da "6.0", ARP alanlarının hepsi sıfır, bazı satırlarda `udp.port`/`tcp.srcport`'ta mDNS metni (`_ipp._tcp.local`).

Kayma yayımlanan **DNN, ML ve ham "Attack traffic" CSV'lerinin hepsinde** aynı, dolayısıyla düzgün bir kaynak yok. Sütun sayısı (63) ve etiketler yerinde olduğu için kaymanın nerede bittiği tek satırdan çıkarılamıyor; tahminle hizalamak güvenilir değil. Diğer 13 türde ve Normal'de `frame.time` her satırda geçerli bir zaman damgası.

Sonuç: model bu iki türü saldırının kendisinden değil, "neredeyse tamamı sıfır, düzeni bozuk satır" kalıbından tanıyordu (MITM her koşulda, kısayolsuz modelde bile F1 = 1,0). **Hizasız satırlar `frame.time` biçimine bakılarak bulunur ve atılır** (`misaligned_mask`, ham veride DDoS_UDP 121.568 + MITM 1.214 = 122.782 satır, %5,53). DDOS kategorisi üç alt türle (HTTP, ICMP, TCP) devam eder; **SPOOFING kategorisi bu veri setinde yoktur.** Duyarlılık analizi için `--keep-misaligned`. Düzeltme yolu olarak ileride MITM'in PCAP kaydından yeniden özellik çıkarılabilir.


## Sonuçlar (19.10.2026, temiz veri, asıl deney)

Ayarlar: `--drop-conflicts --tune --shap --gpu`; hizasız satırlar atıldı; etiket başına en fazla 40.000 satır; stratified 80/20 (seed=42); 5-fold OOF; 30 deneme / 200 bin satırlık ayar araması (Kişi 1 ile aynı protokol); tahminler **tüm test kümesinde** (59.302 satır). Kaggle, GPU (T4). 18.10.2026 sonuçları hizasız satırlar veride iken alınmıştı ve geçersizdir (yerlerini bu bölüm aldı).

**Veri hazırlama:** ham 2.219.201 → hizasız 122.782 satır atıldı → tekrarlar silindikten sonra 676.748 → çakışan 12.963 satır atıldı → örneklem **296.506 satır**, 34 özellik, **6 kategori** (SPOOFING yok). Eğitim 237.204, test 59.302.

**Test kümesinin kullanımı:** hiperparametre araması yalnızca eğitim kümesinin alt örnekleminde 3-fold CV ile yapılır, DSS güvenilirlik ağırlıkları eğitim kümesinin 5-fold OOF tahminlerinden gelir. Test kümesi yalnızca son değerlendirmede kullanılır.

| Model | OOF macro-F1 | Test macro-F1 | Eğitim (s) | Tahmin (ms/1k) | Seçilen ayarlar |
| --- | --- | --- | --- | --- | --- |
| **RF** (birincil) | 0,9941 | **0,9940** | 24,6 | 5,0 | 200 ağaç, derinlik 40, max_features 0,5, min_samples_leaf 2 |
| DT | 0,9938 | 0,9938 | 0,7 | 0,1 | sınırsız derinlik, gini, min_samples_leaf 2 |
| XGB | 0,9919 | 0,9924 | 8,3 (GPU) | 2,7 | derinlik 4, lr 0,2; early stopping 603 ağaç |
| TabM | 0,9915 | 0,9905 | 465 (GPU) | 20,5 | k=32, PLE gömmeleri, ayar araması yok; early stopping 37 epoch |
| LGBM | 0,9911 | 0,9902 | 12,8 | 25,9 | 63 yaprak, lr 0,05; early stopping 145 ağaç |
| LR | 0,7453 | 0,7453 | 43,7 | 0,6 | C = 1 |

RF test F1 (sınıf): BENIGN 0,9996 · RECON 0,9967 · BRUTEFORCE 0,9899 · **WEB 0,9852** · MALWARE 0,9993 · DDOS 0,9930. İnce etiket recall'ı 0,99'un altında olanlar: DDoS_HTTP 0,952, Fingerprinting 0,889.

**DSS (tüm test kümesi):** oylayanlar DT, RF, XGB, LGBM, TabM (LR elendi); macro-F1 **0,9941**. İkili NIDS bakışı: tespit oranı %100,0, yanlış alarm %0,00, kaçırılan saldırı 2 (yaklaşık 51 bin saldırıdan). Aksiyonlar: BLOCK 27.119, ALERT 23.393, ALLOW 7.991, LOG_MONITOR 775, ANALYST_REVIEW 24; **ALLOW edilen saldırı: 1**.

**Bulgular:**

1. **Aşırı uyum yok:** OOF ve test skorları her modelde çok yakın.
2. **TabM**, ayar araması olmadan LGBM ile aynı seviyede, RF'nin binde 3,5 gerisinde. Ekibin durma kuralı (ağırlıksız doğrulama kaybı) TabM'de de doğrulandı: kayba ve doğrulama macro-F1'ine göre en iyi epoch'lar arasında macro-F1 farkı en fazla ~0,001.
3. **En zayıf kategori WEB** (0,985): DDoS_HTTP (recall 0,952) WEB ile karışıyor; içerik sütunları atıldığı için model yalnızca başlık alanlarını görüyor.
4. **SHAP (RF):** her sınıfta en önemli üç özellik neredeyse aynı: `tcp.ack`, `tcp.dstport`, `tcp.seq` (DDOS'ta `tcp.flags`). Sınıfa özgü bir açıklama yok; bkz. ablation ve zaman bölmesi.

## Kısayol özellik ablation deneyi (19.10.2026, temiz veri)

Kod: `src/ablation_dnn_edgeiiot.py`, çıktı: `outputs/dnn_edgeiiot/ablation/`. Protokol: asıl deneydeki satırlar ve aynı 80/20 bölme (seed=42); RF ve DT sabit hiperparametrelerle; yalnızca sütunlar çıkarılır; %95 güven aralıkları 300 bootstrap.

| Senaryo | Çıkarılan | RF test macro-F1 (%95 GA) | DT | Fark (RF) | Başka kategoriyle aynı vektöre düşen satır |
| --- | --- | --- | --- | --- | --- |
| A: Tam | – | 0,9932 (0,9925–0,9939) | 0,9932 | | %0 |
| B: Portsuz | `tcp.dstport`, `udp.port` | 0,9570 (0,9554–0,9586) | 0,9561 | −0,036 | %13,4 |
| C: Sıra/onay yok | `tcp.seq`, `tcp.ack` | 0,8239 (0,8206–0,8270) | 0,8533 | −0,169 | %22,2 |
| D: Sayaç/zaman yok | `mbtcp.trans_id`, `icmp.transmit_timestamp` | 0,9932 (0,9925–0,9938) | 0,9931 | 0,000 | %0 |
| E: Hepsi | 6 sütun | **0,6175** (0,6133–0,6215) | 0,6169 | **−0,376** | **%59,2** |

**Bulgular:**

1. **Yüksek skorun büyük kısmı dört alandan geliyor.** Port ve TCP sıra/onay numaraları çıkınca macro-F1 0,993'ten 0,618'e iniyor; satırların %59'u başka bir kategorideki bir satırla birebir aynı hâle geliyor.
2. **En büyük katkı `tcp.seq`/`tcp.ack`'tan (−0,169), sonra portlardan (−0,036).** Bunlar Wireshark'ın göreli değerleri (bağlantı içindeki konum); kimlik sızıntısı değil, saldırı aracına ve kayıt düzenine bağlı **bağlama özgü kısayol**.
3. **E'de en çok çöken sınıflar:** BRUTEFORCE (F1 0,35), WEB (0,40), MALWARE (0,64), BENIGN (0,70; Normal recall 0,57 → çok sayıda yanlış alarm). İnce etiketlerde XSS (recall 0,20), Uploading (0,22), SQL_injection (0,31), DDoS_HTTP (0,37). Bu saldırıların paketleri aynı HTTP/TCP bağlantılarının sıradan paketleriyle aynı başlığa sahip (Backdoor %98, Ransomware %100, Password %84, Uploading %86 çakışma).
4. **Şüpheli iki sütun temiz:** `mbtcp.trans_id` (22 farklı değer) ve `icmp.transmit_timestamp` (84) tek başına şans düzeyinde (macro-F1 0,11); çıkarmak sonucu değiştirmiyor (D).
5. **Temizlik bulguyu güçlendirdi:** hizasız satırlar veride iken E'de RF 0,675 idi; MITM'in her koşulda F1 = 1,0 alması skoru yapay olarak yükseltiyordu.

## Zaman bazlı bölme kontrolü (19.10.2026, temiz veri)

Kod: `src/split_check_dnn_edgeiiot.py`, çıktı: `outputs/dnn_edgeiiot/split_check/`. Aynı satırlar ve sabit hiperparametreler. **Rastgele:** ince etikete göre stratified 80/20, her seed farklı bölme. **Zaman:** her ince etiketin kayıt sırasına (CSV satır sırası) göre ilk %80'i eğitim, son %20'si test. `frame.time`'da tarih yok (yalnızca günün saati); kayıt sırası ile saat sırası 11 etikette tamamen aynı (Spearman ρ = 1,0), Normal (0,88) ve Ransomware (0,11) gece yarısını geçtiği için satır sırası kullanılır. `frame.time` hiçbir zaman özellik değildir. 5 seed.

| Koşul | Model | Rastgele | Zaman | Fark | Yanlış alarm (rastgele → zaman) | Kaçırılan saldırı (zaman) |
| --- | --- | --- | --- | --- | --- | --- |
| A (34 özellik) | RF | 0,9937 ± 0,0002 | **0,9237 ± 0,0129** | −0,070 | %0,01 → **%3,9** | %0,00 |
| A (34 özellik) | DT | 0,9934 ± 0,0002 | **0,8943 ± 0,0008** | −0,099 | %0,03 → **%4,0** | %0,00 |
| E (kısayolsuz) | RF | 0,6157 ± 0,0014 | 0,6204 ± 0,0001 | +0,005 | %43,1 → %42,0 | %1,2 |
| E (kısayolsuz) | DT | 0,6149 ± 0,0014 | 0,6191 ± 0,0000 | +0,004 | %43,1 → %42,1 | %1,4 |

**Bulgular:**

1. **Rastgele bölme iyimser.** Geçmişle eğitilip "gelecekteki" trafikte denenince 34 özellikli modelin macro-F1'i 0,07–0,10 düşüyor, yanlış alarm oranı yüzlerce kat artıyor (%0,01 → %3,9).
2. **Kaybın tamamı kısayol alanlarından.** Kısayolsuz model zaman bölmesinde kaybetmiyor. Port ve TCP sıra/onay değerleri kayıt ilerledikçe değişiyor; model geçmişteki değerleri ezberlemiş. Ablation ile bağımsız iki kanıt aynı sonucu veriyor.
3. **Güvenlik açısından:** iki koşulda da saldırılar neredeyse hiç kaçırılmıyor; sorun yanlış alarm.

**Karar:** Ana deneyler A (34 özellik) ile yapılır (literatür ve ekip ile karşılaştırılabilirlik); E "kısayolsuz" sağlamlık koşulu olarak bilinmeyen saldırı deneylerinde de raporlanır. Sınırlılık: veri paket düzeyinde; akış düzeyinde özellikler yalnızca arşivdeki ham kayıtlardan çıkarılabilir.

## Maliyet analizi (19.10.2026)

Kod: `src/cost_dnn_edgeiiot.py`, çıktı: `outputs/dnn_edgeiiot/cost/`. Asıl deneyin modelleri yeniden eğitilmeden yüklendi; **hepsi CPU tek çekirdekte** ölçüldü (adil karşılaştırma; GPU'suz edge cihazı için yaklaşık gösterge), XGB ve TabM için ayrıca GPU (T4). Toplu tahmin: 10.000 test satırı, 3 tekrarın medyanı; tek paket: 300 tekil tahminin medyanı.

| Model | Test F1 | Boyut | Eğitim | Toplu (ms / 1.000) | Saniyede paket (1 çekirdek) | Tek paket (ms) | GPU toplu (ms / 1.000) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DT | 0,9938 | 0,4 MB | 0,7 s | 0,17 | ~5,8 milyon | 0,9 | – |
| RF | 0,9940 | 53,2 MB | 24,6 s | 15,8 | ~63 bin | 12,0 | – |
| XGB | 0,9924 | 5,1 MB | 8,3 s (GPU) | 45,9 | ~22 bin | 2,2 | 3,0 |
| LGBM | 0,9902 | 6,1 MB | 12,8 s | 78,8 | ~13 bin | 0,8 | – |
| TabM | 0,9905 | 3,0 MB | 465 s (GPU) | 689 | ~1,5 bin | 10,7 | 20,5 |

**DSS oylayıcıları** (5 modelin 31 alt kümesi; seçim yalnızca OOF macro-F1 ile, test yalnızca raporlama):

| Oylayıcılar | OOF | Test | ALLOW edilen saldırı | Yanlış alarm | Toplu (ms / 1.000) |
| --- | --- | --- | --- | --- | --- |
| Şu anki kural (DT+RF+XGB+LGBM+TabM) | 0,9941 | 0,9941 | 1 | %0,00 | 830 |
| **DT+RF+XGB** (OOF'ta en iyi) | **0,9944** | **0,9946** | 1 | %0,00 | **62** |
| DT (önceden konan "OOF'ta en iyiye ≤0,001 yakın, en hızlı" kuralı) | 0,9938 | 0,9938 | 2 | %0,04 | 0,2 |

**Bulgular:**

1. **DT neredeyse aynı başarıyı ~100 kat daha ucuza veriyor**; kısayol bulgusuyla tutarlı (birkaç alanla karar verilebiliyor).
2. **TabM CPU'da en pahalı model** (RF'nin ~40 katı), GPU'da 34 kat hızlanıyor; model boyutu ise en küçüklerden (3 MB). GPU'suz edge cihazları için bu ödünleşim CP-TabM tartışmasında yazılmalı.
3. **DSS için öneri: DT+RF+XGB.** OOF ve testte en iyi, şu anki kuraldan 13 kat ucuz; farklar binde 1'in altında olduğu için doğru ifade "başarı ve güvenlik değişmeden maliyet 13 kat düşüyor". TabM'in rolü sınıflandırma oylaması değil, görülmemiş saldırı tespiti. Ortak DSS kuralını değiştirdiği için ekip kararı gerekiyor.
4. Sınırlılık: ölçümler Kaggle'da; gerçek bir edge cihazında ölçülmedi.

## Açıklama Doğrulama: SHAP ve LIME (20.10.2026)

Kod: `src/xai_faithfulness_dnn_edgeiiot.py` (özet grafik: `src/xai_faithfulness_summary_dnn_edgeiiot.py`), çıktı: `outputs/dnn_edgeiiot/xai_faithfulness/`. Soru: SHAP ve LIME'ın "önemli" dediği özellikler, modelden gerçekten çıkarıldığında başarıyı düşürenlerle aynı mı? Açıklamalar her alarmda analiste gösterileceği için doğru olmaları gerekir.

**Yöntem.** Temiz veri, tam koşul (A), RF ve DT (ablation ayarları, test macro-F1 0,9932 / 0,9932). Gerçek etki iki şekilde ölçüldü: **drop-one** (her özellik çıkarılıp model yeniden eğitilir, macro-F1 kaybı) ve **permütasyon** (özellik karıştırılır, kayıp). Açıklama yöntemleri: **SHAP** TreeExplainer (sınıf başına 100 test satırı, |değer| ortalaması) ve **LIME** (sınıf başına 50 satır, tahmin edilen sınıf için |ağırlık|). Uyum Spearman/Kendall ve ilk-k Jaccard ile; LIME kararlılığı 30 satırın 3 farklı tohumla yeniden açıklanmasıyla ölçüldü. LIME'ın ayara bağlı olup olmadığını görmek için RF'de iki ek koşu yapıldı (5000 örnek; ayrıklaştırma kapalı; drop-one değerleri ilk koşudan alındı).

![Açıklama doğrulama özeti](../../outputs/dnn_edgeiiot/xai_faithfulness/fig_xai_faithfulness_summary_dnn_edgeiiot_RF_DT.png)

| Spearman (ilk-5 Jaccard) | DT | RF | RF, LIME 5000 | RF, LIME ayrıklaştırmasız |
| --- | --- | --- | --- | --- |
| SHAP ~ permütasyon | **0,89 (1,00)** | **0,63 (0,67)** | – | – |
| SHAP ~ drop-one | 0,57 (0,67) | 0,37 (0,67) | – | – |
| LIME ~ permütasyon | 0,40 (0,43) | 0,44 (0,67) | 0,37 (0,43) | 0,60 (0,43) |
| LIME ~ drop-one | 0,13 (0,43) | 0,17 (0,43) | 0,02 (0,43) | 0,37 (0,67) |
| SHAP ~ LIME | 0,40 | 0,75 | 0,55 | 0,88 |
| LIME kararlılığı: ilk-5 Jaccard ort. (en kötü) | 0,33 (0,00) | 0,33 (0,00) | 0,38 (0,11) | 0,67 (0,11) |

**Bulgular:**

1. **SHAP iki modelde de gerçek etkiyle en uyumlu yöntem** ve deterministik (aynı satır her zaman aynı açıklamayı alır). DSS'de analiste gösterilecek açıklamalar için SHAP seçildi.
2. **LIME yapılandırmaya duyarlı.** Varsayılan (ayrıklaştırmalı) LIME bu veride kararsız (tekrarlarda ilk 5 özelliğin ancak üçte biri korunuyor) ve modelin kullanmadığı alanları (`mqtt.*`, `dns.*`) öne çıkarabiliyor. Örnek sayısını 5000'e çıkarmak düzeltmiyor; **ayrıklaştırmayı kapatmak** düzeltiyor (kararlılık 0,67, SHAP ile uyum 0,88). Olası sebep: çoğu sütun neredeyse hep 0, çeyrek sınırları anlamsızlaşıyor.
3. **İyi ayarlı LIME bile satır bazında kararsız** (en kötü satırda ilk 5'ten yalnızca 1 ortak; ağırlık sıralaması uyumu 0,40). Bu yüzden LIME tamamlayıcı olarak raporlanır, birincil açıklama SHAP'tır.
4. **Drop-one, birbirinin yerini tutan özellikleri küçük gösterir** (`tcp.seq`/`tcp.ack`; RF'de başka ağaçlar telafi ediyor). Bu yüzden permütasyon ikinci referans olarak kullanıldı; SHAP'ın drop-one uyumunun daha düşük olması bu kör noktadan.
5. **Kısayol bulgusu dört yöntemde de aynı:** ilk üç özellik `tcp.ack`, `tcp.dstport`, `tcp.seq` (ablation ve zaman bölmesi bulgularıyla tutarlı).
6. Sınırlılık: yalnızca tam koşulda (A) ve ağaç modelleriyle yapıldı; kısayolsuz koşul (E) ve TabM açıklamaları sonraki adım.

## Görülmemiş saldırı deneyi: temel skorlar (20.10.2026)

Kod: `src/open_set_lofo_dnn_edgeiiot.py` (özet grafik: `src/open_set_summary_dnn_edgeiiot.py`), çıktı: `outputs/dnn_edgeiiot/open_set/`. Toplantı kararıyla deney her kişinin kendi dalında yürütülüyor.

**Protokol (leave-one-family-out).** Ekip bölmesi (80/20, ince etikete göre katmanlı, seed 42) aynen kullanılır. Her turda bir saldırı ailesi (DDOS, RECON, WEB, BRUTEFORCE, MALWARE) eğitimden tamamen çıkarılır; kalan eğitim verisi %90 eğitim / %10 kalibrasyon. Test kümesi asıl deneyle aynıdır; çıkarılan ailenin satırları "bilinmeyen" sayılır. **Eşik yalnızca kalibrasyondaki bilinen satırlarla seçilir** (bilinenlerin %95'i kabul); bilinmeyen aileden hiçbir bilgi kullanılmaz. Koşullar ablation'daki gibidir ve satırlar her koşulda aynıdır (yalnızca sütunlar değişir): **A** tüm 34 özellik, **C** `tcp.seq`/`tcp.ack` çıkarılmış, **E** port, seq/ack ve şüpheli kimlik alanları çıkarılmış.

**Skorlar** (büyük = bilinmeyen): `msp` (1 − en yüksek olasılık), `entropy`, `disagree` (topluluk üyeleri arası karşılıklı bilgi; RF'de 100 ağaç, TabM'de 32 üye), `energy` (TabM, −logsumexp(logit)), `knn` (bilinen eğitim verisinde 5 en yakın komşuya uzaklık, modelden bağımsız).

![Görülmemiş saldırı özeti](../../outputs/dnn_edgeiiot/open_set/fig_open_set_summary_dnn_edgeiiot_RF_TabM.png)

| 5 ailenin ortalaması, AUROC | A: tüm özellikler | **C: seq/ack yok (ana)** | E: kısayolsuz |
| --- | --- | --- | --- |
| Bilinen sınıflarda macro-F1: RF / TabM | 0,99 / 0,99 | 0,86 / 0,88 | 0,64 / 0,64 |
| RF msp / disagree | 0,96 / 0,96 | 0,69 / 0,73 | 0,61 / 0,71 |
| TabM msp / energy | 0,87 / 0,79 | 0,75 / 0,75 | 0,62 / 0,60 |
| **TabM disagree** | 0,90 | 0,86 | **0,73** |
| kNN | **0,98** | **0,88** | 0,67 |
| Sessizce BENIGN'e kaçan: TabM msp / TabM disagree | %14 / %11 | %6 / **%3** | %12 / **%2** |

Aile bazında C (AUROC, TabM disagree / kNN): DDOS 0,78 / **0,91**, RECON **0,90** / 0,89, WEB **0,88** / 0,87, BRUTEFORCE 0,86 / 0,86, MALWARE **0,89** / 0,88.

**Bulgular:**

1. **Standart güven skorları (msp, entropi, enerji) görülmemiş saldırıda aşırı özgüven yüzünden başarısız.** Kısayollar azaldıkça rastgeleye iniyor; E'de görülmemiş DDOS'ta rastgeleden kötü (TabM energy 0,38): model bilinmeyene bilinenlerden daha emin.
2. **En güçlü model içi sinyal topluluk üyelerinin anlaşmazlığı.** İki modelde, üç koşulda ve hemen her ailede msp/enerjiden iyi; sessiz BENIGN kaçışını belirgin azaltıyor (C'de %6 → %3, E'de %12 → %2; E'de görülmemiş MALWARE'de %40 → %0,1). CP-TabM'in dayandığı varsayım için güçlü kanıt.
3. **kNN'nin üstünlüğü kısayollardan geliyor.** A'da görülmemiş ailelerin sayaç/port değerleri eğitim aralığının dışında, uzaklık hemen büyüyor (0,98). C'de TabM anlaşmazlığı 5 ailenin 4'ünde kNN'ye eşit veya iyi; ortalama farkın tamamı DDOS'tan. E'de kNN WEB ve BRUTEFORCE'ta rastgele (0,51 / 0,50) ve ortalamada TabM anlaşmazlığının gerisinde (0,67 / 0,73). Ayrıca kNN eğitim verisini saklamayı ve her pakette uzaklık hesabını gerektirir.
4. **"Bilinende en iyi model, bilinmeyende en güvenli model değildir."** A'da TabM bilinen sınıflarda 0,99 F1'e rağmen görülmemiş MALWARE'in %86'sını BENIGN sanıyor; en iyi skorla bile %53'ü sessizce kaçıyor, energy AUROC 0,41. Aynı aile RF'de %100 yakalanıyor. Olası neden (hipotez): sinir ağlarının veri dışı bölgede aşırı özgüveni ve QuantileTransformer'ın aralık dışı değerleri sınıra sıkıştırması. C'de aynı TabM bu aileyi sessiz kaçış %0 ile yakalıyor.
5. **Ana koşul C.** `tcp.seq`/`tcp.ack` göreli sayaçtır (ezber); hedef port gerçek ağlarda anlamlıdır. A iyimser üst sınır, E en sert dayanıklılık testi; E'de bilinen sınıflar bile ayrılamıyor (F1 0,64).
6. **CP-TabM için hedefler:** (i) bilinen bir sınıfa güçlü benzeyen bilinmeyenler (C'de görülmemiş DDOS'un %76'sı güvenle RECON sanılıyor; TabM 0,78, kNN 0,91), (ii) BRUTEFORCE'taki kalıcı sessiz BENIGN kaçışı (C'de hangi skorla olursa olsun ~%12), (iii) A'daki MALWARE → BENIGN türü aşırı özgüven, (iv) "bilinmeyen" kararının açıklanabilmesi.
7. Notlar: "BENIGN'e kaçan" sınıf tahminini veren modele bağlıdır (kNN yalnız bilinmeyen kararı verir; satırı yanındaki modelin tahminiyle hesaplanır). msp'de E'de "yakalanan %0" hata değildir: bilinenlerin kendisi çok belirsiz olduğundan %95 eşiği en yüksek belirsizlik değerine oturur. RF'de saf yapraklı turlarda `disagree` entropiyle aynıdır.

### Başarı ölçütleri (sonuçlardan ÖNCE belirlendi, 20.10.2026)

CP-TabM, ana koşul **C**'de, 5 ailenin ortalamasıyla, **en iyi temel skorla** (RF ve TabM skorları ile kNN dahil; şu an kNN 0,88, ardından TabM disagree 0,86) karşılaştırılır. Tüm ayarlar yalnızca kalibrasyon verisiyle seçilir; beş ailenin hepsi raporlanır; sonuçlar en az 3 tohumla verilir.

| Sonuç | Ölçüt |
| --- | --- |
| **Açık başarı** | AUROC'ta en iyi temel skordan **en az +0,05**, sessiz BENIGN kaçışında belirgin düşüş (yaklaşık yarıya), bilinen sınıflarda macro-F1 kaybı sade TabM'e göre **en fazla 0,01**; fark tohumlar arası sapmadan büyük |
| **Kısmi başarı** | Ortalamada küçük fark (+0,01–0,05) ama en zor ailelerde (WEB, MALWARE, BRUTEFORCE) ya da sessiz BENIGN kaçışında belirgin iyileşme |
| **Başarısız** | Temel skorlarla aynı veya daha kötü; ya da tespit artarken bilinen başarı belirgin düşüyor. Bu durumda sonuç ve olası nedenleri olduğu gibi raporlanır |

Bileşen testleri: sınıflara bölünmüş üyeler, enerji farkı kaybı ve imza tutarlılığı skoru teker teker çıkarılır; ölçülebilir katkısı olmayan bileşen raporda belirtilir.

### Sonuç ve 3 tohum doğrulaması (21.10.2026, koşul C)

Kod: `src/cp_tune_dnn_edgeiiot.py` (iç prova, ayar seçimi), `src/open_set_lofo.py --model-seed 1|2 --cp-config ...` (ek tohumlar), `src/seed_check_dnn_edgeiiot.py` (özet). Çıktı: `outputs/dnn_edgeiiot/cp_tune/`, `outputs/dnn_edgeiiot/seeds/` (s1, s2 ve özet). Veri bölmesi sabit (seed 42); yalnızca model eğitim tohumu değişir (42, 1, 2).

![Tohum kontrolü](../../outputs/dnn_edgeiiot/seeds/fig_seed_check_dnn_edgeiiot_C_seq_ack_yok.png)

| 5 ailenin ortalaması, 3 tohum | AUROC | Sessiz BENIGN kaçışı | Yakalanan (kal. eşiği) | Bilinen macro-F1 |
| --- | --- | --- | --- | --- |
| **TabM · üye anlaşmazlığı** | **0,862 ± 0,001** | %2,5 ± 0,3 | %48,9 | 0,875 |
| TabM (alt tür etiketleriyle) · anlaşmazlık | 0,826 ± 0,009 | %1,2 ± 0,7 | %42,4 | 0,877 |
| CP-TabM v3 · iç provayla seçilen | 0,805 ± 0,004 | %2,8 ± 0,4 | %29,7 | 0,875 |
| CP-TabM · emin olma derecesi | 0,644 ± 0,023 | %0,2 ± 0,3 | %13,1 | 0,875 |
| kNN (model bağımsız, tek koşu) | 0,881 | %2,7 | %54,1 | – |

**Önceden yazılan ölçütlere göre değerlendirme: başarısız.** CP-TabM, en iyi temel skorun (kNN 0,88; TabM anlaşmazlığı 0,86) gerisinde kaldı; "+0,05 AUROC" çıtasının çok altında. En zor ailelerde de belirgin bir üstünlüğü yok. "Emin olma derecesi" skorunun düşük sessiz kaçışı (%0,2) bir iyileşme sayılmaz: bu skor bilinmeyeni zayıf ayırt ediyor (AUROC 0,64) ve kaçışı daha az şeyi "bilinen" kabul ederek düşürüyor. Aynı analist bütçesinde karşılaştırma iki sinyalli kuralda yapıldı (aşağıda) ve orada da TabM'in kendi skorlarından farkı çıkmadı. Bilinen sınıflarda kayıp yok (0,875; ölçüt en fazla 0,01).

**Tohum kararlılığı:** sonuçlar tohumdan neredeyse bağımsız (TabM anlaşmazlığı ±0,001; CP-TabM ±0,004). Sıralama üç tohumda da aynı; fark tesadüf değil.

**Bileşen testleri yapılmadı:** yöntem bütün hâliyle temel skorları geçemediği için bileşenlerin teker teker çıkarılması anlamını yitirdi. Bunun yerine bir varyant denendi (FP-TabM: üyelere farklı özellik maskeleri); ilk iki ailede (DDOS 0,54, RECON 0,71) sade TabM'in gerisinde kaldığı için durduruldu.

**Sonuç:** Edge-IIoTset'te sade TabM'in üye anlaşmazlığı en iyi ve en kararlı model tabanlı skor. Ekip kararıyla (21.10.2026) ana yöntem TabM + iki sinyalli kural oldu; CP-TabM CICIoT2023'e ayar aktarımıyla, tanımlayıcı karşılaştırma olarak taşınıyor.

## İki sinyalli karar kuralı: başarı ölçütleri (sonuçlardan ÖNCE belirlendi, 21.10.2026 18:51)

Kod: `src/two_signal.py`. Akış: TabM sınıflandırır, üye anlaşmazlığı alarm verir; alarm yoksa ve tahmin BENIGN ise bir kontrol skoru trafiği analiste gönderebilir (DSS'te ALLOW yerine ANALYST_REVIEW). Kontrol eşiği, kalibrasyondaki gerçek BENIGN trafiğin yalnızca q kadarını işaretleyecek şekilde seçilir (analist bütçesi). Karşılaştırılan kontroller aynı q'da: CP-TabM BENIGN uzmanları (`cp_benign_z`), TabM anlaşmazlık / MSP / enerji, kNN.

İki soru: (1) BENIGN kontrolü fikri işe yarıyor mu? (2) Bunun için CP-TabM gerekli mi? Ölçüt q = %1'de sessiz BENIGN kaçışı; kaçışın gerçekten görüldüğü ailelerde (özellikle BRUTEFORCE) ve ailelerin ortalamasında.

| Sonuç | Ölçüt |
| --- | --- |
| **Açık başarı** | q = %1'de CP-TabM kontrolü kaçışı kontrolsüz duruma göre en az yarıya indirir VE TabM'in en iyi kontrol skorundan en az %30 daha düşük kaçış verir |
| **Kısmi başarı** | Kontrol fikri işe yarar (kaçış yarıya iner) ama CP-TabM TabM'in kendi skorlarıyla aşağı yukarı aynıdır: kural tezin katkısı olur, CP-TabM'in değil |
| **Başarısız** | Hiçbir kontrol q ≤ %2'de kaçışı belirgin azaltamaz |

Uyarılar: ilk ölçüm tek tohumludur; sınırdaki bir sonuç 3 tohumla doğrulanmadan başarı sayılmaz. Kaçışın olmadığı ailelerde (ör. DDOS) kontrol yalnızca maliyeti (analist yükü) gösterir.

### Sonuç (21.10.2026, tek tohum, koşul C)

![İki sinyalli kural](../../outputs/dnn_edgeiiot/two_signal/fig_two_signal_dnn_edgeiiot_C_seq_ack_yok.png)

Kontrolsüz (yalnız alarm) sessiz BENIGN kaçışı ortalama %2,8; kaçış yalnızca WEB (%2,3) ve BRUTEFORCE (%11,6) ailelerinde var, DDOS, RECON ve MALWARE'de ~%0.

| 5 ailenin ortalaması, sessiz kaçış | q = %1 | q = %2 | q = %5 | q = %10 |
| --- | --- | --- | --- | --- |
| CP-TabM BENIGN uzmanları | %2,43 | %1,90 | **%0,65** | %0,09 |
| TabM MSP | %2,23 | **%1,54** | %0,90 | %0,03 |
| TabM enerji | %2,23 | %1,71 | %0,75 | %0,09 |
| TabM anlaşmazlık | **%2,22** | %1,75 | %1,04 | %0,06 |
| kNN | %2,78 | %2,78 | %2,59 | %1,91 |

**Önceden yazılan ölçütlere göre değerlendirme:**

1. **Ana ölçüt (q = %1) sağlanmadı:** hiçbir kontrol kaçışı yarıya indiremedi (en iyisi %2,8 → %2,2). Bu nedenle sonuç "açık başarı" ya da ölçütteki tanımıyla "kısmi başarı" değildir.
2. **"Başarısız" da değildir:** q = %2'de kaçış belirgin azalıyor (en iyi TabM MSP ile %45). q = %5'te 4 kat (CP-TabM %0,65, TabM enerji %0,75), q = %10'da neredeyse sıfır. Yani BENIGN kontrolü işe yarıyor ama etkili olması için %1'den büyük bir analist bütçesi gerekiyor.
3. **CP-TabM'in ek katkısı yok:** q ≤ %2'de TabM'in kendi skorlarının gerisinde. q = %5'te en iyi (BRUTEFORCE'ta %2,9'a karşı TabM enerji %3,4), ama fark ölçütteki %30 çıtasının altında ve tek tohumlu. Sessiz kaçışı azaltmak için ayrı bir CP-TabM modeli gerekmiyor; sade TabM'in kendi enerji/MSP skoru aynı işi görüyor.
4. **kNN bu iş için uygun değil:** normale benzeyen saldırıyı uzaklıkla ayıramıyor.
5. **Pratik sonuç (DSS için):** "alarm yoksa ve tahmin BENIGN ise TabM'in emin olma skoruyla ikinci kontrol" kuralı, normal trafiğin %3–4'ünü incelemeye göndererek görülmemiş saldırıların sessiz geçişini yaklaşık 3–4 kat azaltıyor. Bu, CP-TabM'den bağımsız, DSS'e doğrudan eklenebilecek bir kural.


### 3 tohum doğrulaması (21.10.2026, koşul C)

Model eğitim tohumları 42, 1, 2 (veri bölmesi sabit). Çıktı: `outputs/dnn_edgeiiot/two_signal/` (42), `s1/`, `s2/`. Sayılar 5 ailenin ortalaması, tohumlar arası ortalama ± standart sapma. Kontrolsüz (yalnız alarm) sessiz kaçış **%2,52 ± 0,25**.

| Sessiz kaçış (gerçekleşen inceleme) | q = %1 | q = %2 | q = %5 | q = %10 |
| --- | --- | --- | --- | --- |
| **TabM enerji** (ekipte ana skor, 21.10 kararı) | %1,95 ± 0,26 (%0,8) | %1,60 ± 0,12 (%1,5) | **%0,53 ± 0,25** (%3,3) | %0,08 ± 0,01 (%6,3) |
| TabM MSP | %1,98 ± 0,22 (%0,8) | %1,51 ± 0,10 (%1,5) | %0,68 ± 0,34 (%3,2) | %0,05 ± 0,02 (%6,6) |
| TabM anlaşmazlık | %2,06 ± 0,15 (%0,8) | %1,70 ± 0,14 (%1,5) | %0,89 ± 0,36 (%3,6) | %0,10 ± 0,08 (%7,3) |
| CP-TabM BENIGN uzmanları | %2,02 ± 0,36 (%0,8) | %1,63 ± 0,25 (%1,7) | %0,45 ± 0,18 (%4,0) | %0,06 ± 0,03 (%5,6) |
| kNN | %2,48 ± 0,26 (%1,0) | %2,48 ± 0,26 (%1,6) | %2,31 ± 0,24 (%3,9) | %1,73 ± 0,16 (%8,0) |

En zor aileler (TabM enerji): **BRUTEFORCE** kontrolsüz %10,7 ± 0,8 → q = %1'de %9,0 ± 0,9 → q = %5'te **%2,3 ± 1,3**; **WEB** %1,75 ± 0,49 → %0,60 → %0,23.

**Tek tohumlu değerlendirme üç tohumla doğrulandı:**

1. **Ana ölçüt (q = %1'de yarıya iniş) sağlanmadı:** en iyi skorla kaçış %2,52'den %1,95'e iniyor (yaklaşık %23 azalma).
2. **BENIGN kontrolü q = %5'te sağlam şekilde çalışıyor:** kaçış %2,52 ± 0,25'ten %0,53 ± 0,25'e (yaklaşık %79 azalma). Fark tohum sapmasının çok üstünde; üç tohumda da yön ve büyüklük aynı.
3. **CP-TabM'in ek katkısı yok:** q = %5'te %0,45 ± 0,18 ile TabM enerjisi (%0,53 ± 0,25) arasındaki fark tohum sapmasının içinde. Tek tohumda görülen küçük üstünlük tesadüftü (tohum 1'de TabM enerjisi daha iyi).
4. **Gerçekleşen inceleme bütçenin altında (tanımdan):** q = %5'te normal trafiğin %3,2–4,0'ı incelemeye gidiyor. Bütçe q, yalnızca alarm almamış ve BENIGN denmiş BENIGN satırlarına uygulanıyor; gerçekleşen oran ise bütün BENIGN satırlarına bölünüyor (bu küme BENIGN'in ~%65–75'i, yani ~0,7 × %5 ≈ %3,5). Dağılım farkı değil, oranın paydası farklı. (Düzeltme 23.10.2026: ilk yazımda bunu kalibrasyon–test dağılım farkına bağlamıştık; açıklamayı CICIoT2023 raporu doğru verdi.) Analist yükü raporlanırken gerçekleşen oran kullanılır.
5. **Pratik sonuç:** "alarm yoksa ve tahmin BENIGN ise TabM'in enerji skoruyla ikinci kontrol" kuralı, normal trafiğin yaklaşık %3'ünü analiste göndererek görülmemiş saldırıların sessiz geçişini yaklaşık 5 kat azaltıyor. Ek model gerekmiyor. **Toplam analist yükü (düzeltme 25.10.2026):** bu %3 yalnız kontrolün yükü. TabM alarmı da normal trafiğin bir kısmını analiste gönderiyor (kayıtlı satırlardan, 3 tohum: %3,0 / %3,4 / %2,8); q = %5'te toplam yük yaklaşık %6. CICIoT2023'te aynı alarmın tek başına yükü %16, toplam %23 (`data/dataset_23/README.md`, gerçek DSS'te BENIGN kontrolü).

### Gerçek DSS'te BENIGN kontrolü (25.10.2026, koşul C, tohum 42)

İki sinyalli kural yukarıda TabM'in kendi kararına uygulandı; asıl DSS ise DT, RF, XGB, LGBM ve TabM'i birleştirir. Aynı bekçi (TabM: alarm = üye anlaşmazlığı, kontrol = enerji) gerçek DSS'in kararına uygulandı: `python src/dss_guard.py --dataset dnn_edgeiiot --data-file <csv> --params-from metrics` → `outputs/dnn_edgeiiot/dss_guard/dss_guard_C_seq_ack_yok.json` (Kaggle T4, 120 dk). Her ailede oylayanlar (sabit) asıl deneyin ayarlarıyla (`metrics.json`; asıl deneyin Kaggle klasörü artık yok, ayarlar aynı) 5-fold OOF ağırlıklarıyla yeniden eğitildi; aksiyonlar `main.py`'nin kuralıyla. 5 ailenin ortalaması:

| Kurulum | Görülmemiş saldırı: gerçek ALLOW | Görülmemiş: analiste | Normal trafik: analiste |
| --- | --- | --- | --- |
| Yalnız DSS | %2,5 | %9,2 | %1,6 |
| DSS + TabM alarmı (q = 0) | %2,1 | %50,9 | %4,5 |
| **DSS + alarm + enerji kontrolü, q = %5** | **%0,8** | %53,3 | **%8,1** |
| DSS + alarm + enerji kontrolü, q = %10 | %0,02 | %54,3 | %11,4 |

- **Kural gerçek DSS'te çalışıyor:** q = %5'te gerçek ALLOW %2,5'ten %0,8'e (yaklaşık 3 kat), q = %10'da neredeyse sıfıra iniyor. Normal trafikte toplam analist yükü %8.
- **Burada katkının çoğu enerji kontrolünden geliyor** (alarm %2,5 → %2,1; kontrol %2,1 → %0,8). CICIoT2023'te tersi: katkının çoğu alarmdan, kontrol az ekliyor.
- **Kontrolü TabM'in ya da DSS'in kararına uygulamak sonucu değiştirmiyor** (q = %5'te sessiz kaçış %0,75 ve %1,09).
- **Aile başına (gerçek ALLOW, yalnız DSS → q = %5):** BRUTEFORCE %10,4 → %3,6, WEB %1,9 → %0,5; DDOS, RECON, MALWARE ~%0 (DSS'in BENIGN dediği görülmemiş MALWARE'in hepsi düşük güvenle LOG_MONITOR/REVIEW alıyor, hiçbiri ALLOW değil).
- Yalnız DSS bile görülmemiş saldırıların %58'ine BLOCK/ALERT, %31'ine LOG_MONITOR veriyor.

**İki veri seti (gerçek DSS, q = %5):**

| | Edge-IIoTset | CICIoT2023 |
| --- | --- | --- |
| Görülmemiş saldırı ALLOW: yalnız DSS → kural | %2,5 → %0,8 | %6,0 → %4,1 |
| Normal trafik analiste: yalnız DSS → kural | %1,6 → %8,1 | %6,4 → %23,3 |
| Katkının kaynağı | enerji kontrolü | TabM alarmı |

Saldırıların normal trafikten ayırt edilebildiği veride kural düşük bedelle büyük kazanç sağlıyor; ayırt edilemediği veride kazanç küçük, bedel büyük. Sınırlılık: tek tohum (42).

### KEŞİF (sonuçlardan sonra tanımlandı): alarmı kademelendirmek

Gülsü'nün aracı `src/alarm_tiers.py` (dss_guard satır dosyalarından, yeni eğitim yok). Alt kademe yalnız yükseltir; BLOCK/ALERT düşmez. **tek**: alarm → ANALYST_REVIEW (dss_guard ile birebir aynı çıktı); **skor**: alarm skoru kalibrasyondaki bilinenlerin %95–99'u arası → en az LOG_MONITOR, %99 üstü → ANALYST_REVIEW; **ciddiyet**: alarm + DSS sınıfı BENIGN/RECON → en az LOG_MONITOR, diğerleri → ANALYST_REVIEW. 5 ailenin ortalaması:

| Kurulum | q | Görülmemiş: ALLOW | Görülmemiş: analiste | Normal trafik: analiste |
| --- | --- | --- | --- | --- |
| tek | 0 | %2,1 | %50,9 | %4,5 |
| **skor** | 0 | %2,1 | %41,1 | **%1,9** |
| ciddiyet | 0 | %2,1 | %36,9 | %2,1 |
| tek | %5 | %0,8 | %53,3 | %8,1 |
| **skor** | %5 | %0,8 | %43,5 | **%5,6** |
| ciddiyet | %5 | %0,8 | %39,3 | %5,8 |

- Skor kademesi ALLOW'u değiştirmeden normal trafikte analist yükünü q = 0'da %4,5 → %1,9, q = %5'te %8,1 → %5,6'ya indiriyor (CICIoT2023'te %20,5 → %8,3).
- **Ciddiyet varyantının riski burada daha belirgin:** görülmemiş DDOS'un analiste gitme oranı tek kademede %49, skor varyantında %46,5, ciddiyet varyantında **%3,2** (RECON sanılan DDoS satırları alt kademeye kayıyor; DSS'ten ALERT aldıkları için ALLOW olmuyorlar ama insan incelemesine gitmiyorlar). Bu yüzden skor varyantı tercih edilir; ciddiyet karşılaştırma için raporlanır.
- Satır dosyaları (`rows_*.npz`) Kaggle çıktısından indirilip `-f` ile eklendi (`.gitignore` `*.npz`'i yok sayıyor).

## Bilinmeyen Kararının Açıklanması (XAI-2), analiz planı (sonuçlardan ÖNCE yazıldı, 26.10.2026)

Soru: TabM bekçisi (alarm = üye anlaşmazlığı, kontrol = enerji) bir trafiği neden şüpheli buluyor ve bu açıklama doğru mu? Başarı eşiği konmadı; aşağıdaki ölçümlerin **tamamı** raporlanır (seçici raporlama yok).

- **Kod:** `src/xai_unknown_decision.py` (ortak araç, `--dataset`). Koşul C, tohum 42; LOFO bölmesi `dss_guard.py` ile aynı. TabM her ailede bir kez eğitilip kaydedilir; skorlar `dss_guard` satır dosyalarıyla karşılaştırılarak doğrulanır (sıra korelasyonu raporlanır).
- **Aileler:** BRUTEFORCE ve WEB (Edge-IIoTset). Aynı komut diğer veri setlerinde de çalışır.
- **Açıklanan satırlar** (her grupta en fazla 50, rastgele, seed 42): (1) alarm alan görülmemiş saldırı, (2) alarm almamış, DSS'in BENIGN dediği ve kontrolde yakalanan görülmemiş saldırı (q = %5), (3) aynı durumda kontrolden geçen (kaçan) görülmemiş saldırı, (4) alarmla analiste giden normal trafik, (5) kontrolle analiste giden normal trafik.
- **Açıklama:** anlaşmazlık ve enerji skorları için permütasyon Shapley değerleri (kütüphanesiz uygulama; antitetik permütasyonlar), karşılaştırma tabanı bilinen eğitim trafiğinden rastgele satırlar.
- **Plandan sapma (kod yazılırken, sonuçlardan ÖNCE):** karşılaştırma tabanı bilinen eğitim trafiğinin tamamı yerine yalnız bilinen **normal (BENIGN)** eğitim satırları. Neden: tüm bilinen trafik tabanında saldırı satırları da olduğu için bazı satırlarda taban skoru açıklanan satırın skorundan yüksek çıkıyor, göreli düşüş tanımsızlaşıyordu (payda ≤ 0). Normal taban "bu satırı normalden ayıran ne?" sorusuna da doğrudan karşılık geliyor. Bu yüzden ham düşüş bilinen trafiğin çeyrekler açıklığı (IQR) biriminde verilir; göreli düşüş yalnız satırın skoru tabanı en az 0,1 IQR aştığında hesaplanır.
- **Sadakat:** bir satırı şüpheli yapan skor için (gruplar 1 ve 4: anlaşmazlık; 2 ve 5: enerji) Shapley değerine göre en çok artıran k özellik, bilinen trafikten alınan değerlerle değiştirilir; k = 1–10 için skordaki düşüş (ham ve satırın taban skoruna göre göreli). Aynısı rastgele k özellikle (20 tekrar). Raporlanan: ortalama silme eğrileri, eğri altı alan (AUC), satır başına eşleştirilmiş fark (SHAP − rastgele), SHAP'ın rastgeleden iyi olduğu satır oranı, Wilcoxon işaretli sıra testi.
- **Yan bulgu (port sorusu):** koşul C'de portlar (`tcp.dstport`, `udp.port`) veride duruyor. Her grup ve skor için toplam |Shapley| içinde port özelliklerinin payı raporlanır: bekçi bilinmeyeni davranıştan mı tanıyor, kısayoldan mı?
- **Çıktı:** en önemli özellikler (grup ve skor başına), sadakat tabloları ve eğrileri, örnek analist kartları (en çok katkı veren 3 özellik, değeri ve bilinen trafikteki yüzdelik konumu).
- **Kaçan satırlar (grup 3)** için skor zaten düşük olduğundan sadakat testi anlamlı değil; bu grup yalnız "neden şüphelenilmedi" karşılaştırması için açıklanır.

## Bilinmeyen Kararının Açıklanması (XAI-2): sonuçlar (26.10.2026)

Kod: `src/xai_unknown_decision.py` (koşu `xai_guard.py` adıyla yapıldı, sonra yeniden adlandırıldı; sayılar aynı). Çıktı: `outputs/dnn_edgeiiot/xai_unknown_decision/`, kayıt: `outputs/dnn_edgeiiot/logs/log_xai_unknown_decision_C.txt`. Koşul C, tohum 42, q = %5, her grupta 50 satır; Kaggle GPU, 9,6 dk.

![Silme eğrileri](../../outputs/dnn_edgeiiot/xai_unknown_decision/fig_xai_unknown_decision_dnn_edgeiiot_C_seq_ack_yok.png)

**Doğrulama kontrolleri:** yeniden eğitilen TabM, `dss_guard` koşusundakiyle birebir aynı (anlaşmazlık ve enerji skorlarında sıra korelasyonu 1,0; alarm uyumu 1,0). Shapley değerlerinin toplamı = skor − taban ortalaması (verimlilik farkı ≤ 1e-6).

**Sadakat: enerji kontrolü** (göreli düşüş = satırın tabanı aşan skorunun ne kadarı geri alındı):

| Aile · grup | AUC SHAP / rastgele (IQR) | Göreli düşüş k=1 / k=5, SHAP | k=5, rastgele | SHAP daha iyi | Wilcoxon p |
|---|---|---|---|---|---|
| BRUTEFORCE · kontrolde yakalanan bilinmeyen | 0,72 / 0,11 | %19 / %84 | %10 | %100 | 2e-15 |
| BRUTEFORCE · kontrolle analiste giden normal | 0,72 / 0,10 | %17 / %84 | %9 | %100 | 2e-15 |
| WEB · kontrolde yakalanan bilinmeyen | 0,84 / 0,10 | %57 / %103 | %9 | %100 | 2e-15 |
| WEB · kontrolle analiste giden normal | 0,78 / 0,08 | %53 / %103 | %7 | %100 | 2e-15 |

**Sadakat: alarm (üye anlaşmazlığı)** (eksi değer = özellik değiştirilince skor **arttı**):

| Aile · grup | AUC SHAP / rastgele (IQR) | Satır başına fark, medyan | SHAP daha iyi | Wilcoxon p |
|---|---|---|---|---|
| BRUTEFORCE · alarm alan bilinmeyen | 15,1 / −70,1 | 62,4 | %94 | 3e-11 |
| BRUTEFORCE · alarmla analiste giden normal | −37,7 / −54,1 | 12,5 | %72 | 1e-4 |
| WEB · alarm alan bilinmeyen | −27,6 / −60,2 | 36,4 | %84 | 2e-9 |
| WEB · alarmla analiste giden normal | −10,8 / −35,8 | 24,9 | %100 | 2e-15 |

**En önemli özellikler ve port payı** (toplam |Shapley| içinde `tcp.dstport` + `udp.port`):

- Enerji: her grupta en önemli özellik `tcp.dstport`; ardından BRUTEFORCE'ta `tcp.len`, WEB'de `tcp.connection.rst`. Port payı %45–65 (tek istisna: WEB'de sessiz kaçanlar %34).
- Anlaşmazlık: port payı %23–42. Alarm alan bilinmeyende BRUTEFORCE'ta `tcp.dstport` ve `http.content_length`, WEB'de `http.response` önde. Normal trafikteki yanlış alarmlarda BRUTEFORCE'ta `tcp.connection.rst` ve `tcp.flags.ack` önde.
- Sessiz kaçanlar (açıklandı, sadakat testi yok): WEB'de `tcp.flags.ack`, `tcp.connection.rst` ve `tcp.dstport`; port payı enerji için %34 (yakalananlarda %65).

**Yorum:**

1. **Enerji kontrolünün açıklamaları sadık.** SHAP'ın gösterdiği 5 özellik geri alınınca skorun tabanı aşan kısmının %84–103'ü kayboluyor; rastgele 5 özellikte %7–10. Dört grubun hepsinde 50 satırın 50'sinde SHAP daha iyi. Analiste bu kontrolün açıklaması güvenle gösterilebilir.
2. **Anlaşmazlık açıklamaları rastgeleden iyi, ama silme testi bu skor için temiz değil.** Özellik değiştirmek çoğu zaman anlaşmazlığı **artırıyor**; rastgele değişiklikte daha da çok. Muhtemel neden: anlaşmazlık "bu satır tanıdık değil" sinyali ve bir satıra başka satırdan değer koymak veride hiç görülmemiş karışımlar üretiyor (dağılım dışına itme). Yani silme testi bu skorda hem açıklamanın hem testin kendisinin etkisini ölçüyor. SHAP'ın rastgeleden üstünlüğü dört grupta da anlamlı; mutlak düşüş ise yalnız BRUTEFORCE alarm grubunda ilk 3 özellikte görülüyor. Tezde bu sınırlılık açıkça yazılır; anlaşmazlık açıklamaları analiste "dikkatle" etiketiyle gösterilir.
3. **Port sorusu (yan bulgu):** enerji kontrolü kararının yaklaşık yarısından fazlasını hedef porta dayandırıyor. Yakalanan bilinmeyen saldırı da, yanlış alarm veren normal trafik de aynı şekilde açıklanıyor: "hedef port normal trafikte alışılmadık" (çoğunlukla yüksek, geçici portlar). WEB'de sessiz kaçanlarda port payının düşük olması (%34'e karşı %65) aynı tabloyla tutarlı: portu normal görünen saldırı kontrolden geçiyor. Port, paket başlığının gerçek bir alanı (seq/ack gibi oturuma özel sayaç değil), ama kısmen yön ve oturum bilgisi taşıyor. **Önerilen ek kontrol (yeni koşu, sonuçtan önce not edildi):** iki sinyal kuralını portların da çıkarıldığı koşul E'de tekrarlamak; bekçinin katkısı port olmadan ne kadar kalıyor?

## Kaçışların Karşı-Olgusal Açıklaması (XAI-3), analiz planı (sonuçlardan ÖNCE yazıldı, 26.10.2026)

Soru: Bekçiden sessizce geçen (alarm yok, DSS BENIGN dedi, enerji kontrolünden de geçti) görülmemiş saldırı satırı **hangi özellikleri ne kadar farklı olsaydı yakalanırdı?** Bilinmeyen Kararının Açıklanması (XAI-2) "neden şüphelenildi?" sorusunu cevaplıyor; bu iş "neden şüphelenilmedi, ne olsaydı şüphelenilirdi?" sorusunu cevaplıyor. Amaç bekçinin kör noktalarının haritası: kaçışlar hangi özelliklerde normal trafiğe benziyor? Başarı eşiği konmadı; aşağıdaki ölçümlerin **tamamı** raporlanır.

- **Kod:** `src/xai_escape_counterfactual.py` (ortak araç, `--dataset`). Bölme, TabM modeli, eşikler ve satır grupları Bilinmeyen Kararının Açıklanması (XAI-2) koşusuyla aynı; kaydedilen TabM modelleri (`outputs/dnn_edgeiiot/xai_unknown_decision/models/`) yeniden kullanılır (yeniden eğitim yok).
- **Aileler:** BRUTEFORCE ve WEB (Edge-IIoTset), koşul C, tohum 42, q = %5.
- **Açıklanan satırlar:** sessiz kaçan görülmemiş saldırı satırları (XAI-2'deki grup 3), en fazla 50, rastgele, seed 42.
- **"Yakalandı" tanımı:** anlaşmazlık ≥ alarm eşiği **veya** enerji ≥ q = %5 kontrol eşiği (iki eşik de bilinen kalibrasyon verisinden, XAI-2 ile aynı). Değişen satırda DSS kararı yeniden hesaplanmaz; DSS'in BENIGN demeye devam ettiği varsayılır (sınırlılık olarak yazılır).
- **Arama (kütüphanesiz, açgözlü):** her adımda tek bir özelliğin değeri, bilinen eğitim trafiğindeki o özelliğin yüzdeliklerinden (%5, %15, …, %95; 10 değer) biriyle değiştirilir; yakalanma payını en çok artıran değişiklik seçilir. Pay = max(anlaşmazlık / alarm eşiği, enerji / kontrol eşiği); 1'e ulaşınca satır yakalanmış olur. En fazla k = 5 özellik değiştirilir. Böylece önerilen değerler veride gerçekten görülen değerlerdir (uydurma değer yok).
- **Raporlanan:** (1) başlangıç payı dağılımı (kaçışlar eşiğe ne kadar yakındı); (2) k = 1–5 için yakalanma oranı eğrisi; (3) yakalanan satırlarda gereken özellik sayısı ve değişim büyüklüğü (IQR biriminde); (4) karşı-olgularda en sık değişen özellikler (aile başına "kör nokta" listesi) ve hangi sinyali tetiklediği (alarm mı enerji mi); (5) **rastgele taban:** aynı k ile rastgele özellik ve rastgele yüzdelik değer (20 tekrar); aynı yakalanma oranı eğrisi; (6) **XAI-2 ile tutarlılık:** karşı-olguda değişen özellikler, aynı satırın XAI-2 Shapley sıralamasında kaçıncı sırada (sıra korelasyonu ve ilk-5 örtüşmesi); (7) **gerçekçilik:** karşı-olgu satırının bilinen eğitim trafiğindeki en yakın komşusuna uzaklığı, gerçek bilinen satırların kendi en yakın komşularına uzaklığıyla karşılaştırılır (oran ve yüzdelik); (8) port payı: karşı-olgularda `tcp.dstport` / `udp.port` değişikliklerinin oranı (XAI-2 port sorusunun devamı).
- **Plandan sapmalar ve ek analiz (kod yazılırken, sonuçlardan ÖNCE, 26.10.2026):**
  1. *Pay tanımı:* enerji skoru negatif değerler aldığı için "skor / eşik" oranı anlamsız oluyor. Bunun yerine her skorun eşiğe uzaklığı, kalibrasyondaki IQR'si birimiyle: pay = max((anlaşmazlık − alarm eşiği) / IQR, (enerji − kontrol eşiği) / IQR); pay > 0 ise yakalanır. "Yakalandı" tanımı değişmiyor (skor eşiği aşıyor), yalnız iki sinyali birleştiren ölçek değişti.
  2. *Satırlar:* rastgele yeni örneklem yerine Bilinmeyen Kararının Açıklanması (XAI-2) koşusunun sessiz kaçan örneklemiyle aynı 50 satır (aynı seed ile rastgele seçilmişti); böylece (6) numaralı tutarlılık ölçümü aynı satırlarda yapılabiliyor.
  3. *Ek analiz:* aynı arama yalnız enerji kontrolü için de yapılır (alarm sayılmaz). Neden: XAI-2'de anlaşmazlığın veride görülmemiş karışımlarla kolayca yükseldiği görüldü; o yüzden "alarmla yakalandı" sonucu kısmen yapay olabilir. Enerji kontrolünün açıklamaları ise sadık çıktı. İki sonuç da raporlanır.
- **Yorumda dikkat:** karşı-olgu "saldırganın bekçiyi atlatmak için ne yapması gerekir" sorusuna da ters yönden ipucu verir; tezde savunma amaçlı (kör nokta) çerçevesinde yazılır.
- **Literatür konumu:** ağ saldırı tespitinde karşı-olgusal açıklamalar kapalı küme sınıflandırma için çalışılmış (ör. arXiv 2507.17161, 2025); görülmemiş saldırı bekçisinin **kaçışlarına** uygulanmasına kısa aramada rastlanmadı. Tez yazılmadan önce ayrıntılı literatür taraması yapılacak; "ilk" iddiası ancak ondan sonra.

## Kaçışların Karşı-Olgusal Açıklaması (XAI-3): sonuçlar (26.10.2026)

Kod: `src/xai_escape_counterfactual.py`. Çıktı: `outputs/dnn_edgeiiot/xai_escape_counterfactual/`, kayıt: `outputs/dnn_edgeiiot/logs/log_xai_escape_counterfactual_C.txt`. Koşul C, tohum 42, q = %5; XAI-2'nin kayıtlı TabM'i (dss_guard ile uyum 1,0) ve aynı 50'şer sessiz kaçan satır. Kaggle GPU, 2 dk.

![Kaçışların karşı-olgusal açıklaması](../../outputs/dnn_edgeiiot/xai_escape_counterfactual/fig_xai_escape_counterfactual_dnn_edgeiiot_C_seq_ack_yok.png)

| | BRUTEFORCE | WEB |
|---|---|---|
| Sessiz kaçan (açıklanan) | 195 (50) | 66 (50) |
| (1) Başlangıç payı, medyan [%10–%90] (IQR) | −0,020 [−0,026, −0,008] | −0,018 [−0,63, −0,006] |
| Alarm eşiğine uzaklık / enerji eşiğine uzaklık, medyan | −4,65 / −0,020 | −2,64 / −0,018 |
| (2) Yakalanma k = 1…5, alarm veya enerji: karşı-olgu | %100 (k = 1'de) | %100 (k = 1'de) |
| … rastgele | %14 → %28 → %39 → %48 → %56 | %16 → %30 → %41 → %50 → %59 |
| Ek: yalnız enerji: karşı-olgu | %100 (k = 1'de) | %100 (k = 1'de) |
| … rastgele | %9 → %17 → %22 → %29 → %36 | %10 → %18 → %25 → %32 → %38 |
| (3) Değişim büyüklüğü, medyan (özellik IQR'si) | 1,0 (yalnız enerji: 0,71) | 2,1 (yalnız enerji: 2,1) |
| (4) En sık değişen, alarm veya enerji | `tcp.connection.syn` 0→1 (40/50), `tcp.connection.rst` 0→1 (7) | `tcp.len` 0→495 (34), `icmp.seq_le` 0→44615 (15) |
| … tetiklenen sinyal | alarm + enerji 38, yalnız alarm 12 | alarm + enerji 35, yalnız alarm 15 |
| (4) En sık değişen, yalnız enerji | `tcp.len` 0→108 (35), `tcp.connection.rst` 0→1 (12), `tcp.dstport` (3) | `tcp.len` 0→495 (34), `tcp.dstport` ~60 900→4321 (16) |
| (6) XAI-2 ile tutarlılık: kazanç–\|Shapley\| sıra korelasyonu, medyan | −0,30 | −0,38 |
| … değişen özelliğin \|Shapley\| sırası (medyan) / ilk-5'te olma | 17 / %20 | 5 / %68 |
| (7) Gerçekçilik: en yakın bilinen satıra uzaklık, özgün kaçış / karşı-olgu (medyan) | 0,00007 / 1,0 | 0,00006 / 1,7 |
| (8) Port değişikliği payı: alarm veya enerji / yalnız enerji | %0 / %6 | %0 / %32 |

**Yorum:**

1. **Kaçışlar enerji eşiğinin hemen altında, "kıl payı" kaçışlar.** Enerji eşiğine uzaklık medyanı −0,02 IQR; alarm eşiğinden ise çok uzaklar (−2,6 ile −4,6 IQR). Yani bu satırları sessiz bırakan karar, alarm değil enerji kontrolünün sınırı. Bu yüzden tek bir değişiklik her satırı yakalatıyor (karşı-olgu k = 1'de %100); rastgele tek değişiklik bile %9–16'sını yakalatıyor. Yakalanma oranı eğrisi bu yüzden bu veride ayırt edici değil; asıl bilgi **hangi** değişikliğin seçildiğinde.
2. **"Alarm veya enerji" karşı-olguları büyük ölçüde gerçek dışı.** BRUTEFORCE'ta mevcut pakete SYN bayrağı eklemek, WEB'de HTTP paketine ICMP sıra numarası yazmak gibi, veride birlikte görülmeyen değerler. Satırların hepsinde alarm da tetikleniyor ve karşı-olgular bilinen trafiğe 1,0–1,7 IQR uzaklıkta (özgün kaçışlar ise ≈ 0). Bu, XAI-2'deki bulguyla aynı: anlaşmazlık gerçek dışı karışımlarla kolayca yükseliyor. Bu kısım kör nokta hakkında bilgi vermiyor; sınırlılık olarak raporlanır.
3. **Asıl kör nokta haritası "yalnız enerji" analizinden geliyor: yükü olmayan (payload'suz) TCP paketleri.** Kaçan satırların çoğunda `tcp.len` = 0; paket boyu normal trafikte görülen bir değere (108 ya da 495 bayt) çekilince enerji kontrolü yakalıyor (BRUTEFORCE'ta 35/50, WEB'de 34/50). Kalanlarda RST bayrağı (BRUTEFORCE 12/50) ve hedef port (WEB 16/50). Yorum: saldırı oturumlarının yük taşımayan kontrol paketleri (ACK gibi) paket düzeyindeki özelliklerde normal trafiğin kontrol paketleriyle aynı görünüyor.
4. **Kaçışlar bilinen eğitim trafiğinde neredeyse birebir eşine sahip** (en yakın komşu uzaklığı ≈ 0; satırların %12–24'ünde tam olarak 0). Bu özelliklerle hiçbir paket düzeyindeki dedektör bu satırları ayıramaz; bu, yöntemin değil özellik temsilinin sınırı. Akış veya oturum düzeyindeki özellikler (aynı bağlantının diğer paketleri) bu kör noktayı kapatmanın doğal yolu; tezde gelecek çalışma olarak yazılır.
5. **Port kör noktanın ana sebebi değil.** Gerçekçi (yalnız enerji) karşı-olgularda port payı BRUTEFORCE'ta %6, WEB'de %32; asıl özellik paket boyu. XAI-2'nin "bekçi porta çok bakıyor" bulgusu geçerli, ama kaçışları açıklayan şey port değil.
6. **XAI-2 ile tutarlılık düşük, ve bu beklenen bir ayrım.** Shapley değeri "mevcut değerler satırı normalden ne kadar ayırıyor" sorusunu, karşı-olgu ise "hangi değişiklik eşiği aştırır" sorusunu cevaplıyor. Kaçışta `tcp.len` = 0 veya bayrak = 0 olduğunda normal tabanla aynı değerde olduğu için Shapley değeri ≈ 0; ama değiştirilince etkisi büyük. İki açıklama birbirini tamamlıyor; analist kartında ikisi ayrı sorular olarak gösterilmeli.
7. **Gerçekçilik (7):** planda iki karşılaştırma biçimi yazılıydı (oran ve yüzdelik; başarı eşiği değil). **Yüzdelik** sonuç veriyor: karşı-olguların en yakın komşu uzaklığı, gerçek bilinen satırların %99,9'undan büyük (iki ailede de medyan yüzdelik 99,9), yani karşı-olgular bilinen trafikteki satırlardan belirgin şekilde daha "yalnız". **Oran** ise kullanılamıyor: gerçek bilinen satırların en yakın komşu uzaklığı medyanı 0 (koşul C'de çok sayıda satır özellik uzayında tekrarlanıyor), bu yüzden oranın paydası 0. Ek bilgi olarak özgün kaçışın uzaklığı (≈ 0) ile karşı-olgununki (1,0–1,7) yan yana verildi (sonuçlardan sonra eklenen gösterim; ham sayılar JSON'da).

**Sonradan önerilen kontrol (ön kayıtlı değil):** kaçan satırların en yakın bilinen eşinin etiketi. Beklenti: çoğunlukla BENIGN (DSS de BENIGN dedi). Doğrulanırsa 4. madde "kaçışlar normal trafikle ayırt edilemez" olarak kesinleşir.

## Ek kontroller: kaçışların eşi ve portsuz bekçi, analiz planı (sonuçlardan ÖNCE yazıldı, 26.10.2026)

İki soru XAI-2 ve XAI-3 sonuçlarından doğdu; ikisi de **sonradan önerilen** (ön kayıtlı ana analizlerin parçası değil), ama ne ölçüleceği koşudan önce burada yazıldı. Eşik yok, tamamı raporlanır.

**1. Eş kontrolü** (`src/xai_escape_counterfactual.py`, 7. madde; XAI-3 aynı ayarlarla yeniden koşar, önceki sayılar değişmemeli):
- Görülmemiş saldırı gruplarının **tamamı** için (alarm alan, kontrolde yakalanan, sessiz kaçan; örneklem değil), bilinen eğitim trafiğindeki en yakın satır (ölçekli uzay, tüm eğitim satırları).
- Raporlanan: uzaklık medyanı, birebir eş (uzaklık 0) oranı, en yakın eşin kategori dağılımı ve birebir eşlerin kategori dağılımı.
- Soru: sessiz kaçanların eşleri çoğunlukla BENIGN mi? Yakalanan gruplarla farkı ne?

**2. Portsuz bekçi** (`src/two_signal.py --condition E_hepsi_cikarildi`, tohum 42; CP ayarı koşul C'den aktarılır, ana kontrol yine `tabm_energy`):
- Koşul E: C'de çıkarılanlara ek olarak portlar (`tcp.dstport`, `udp.port`) ve sayaçlar (`mbtcp.trans_id`, `icmp.transmit_timestamp`) da çıkarılır.
- Raporlanan, koşul C'nin tohum 42 koşusuyla yan yana, q = %0,5 / 1 / 2 / 5 / 10 için ve 5 aile ortalaması ile aile başına: kontrolsüz (yalnız alarm) sessiz kaçış, kontrollü sessiz kaçış, normal trafiğin analiste gitme oranı, yakalanan bilinmeyen oranı.
- Soru: port olmadan bekçinin katkısı (kontrolsüz → kontrollü sessiz kaçış düşüşü) ne kadar kalıyor?
- Not: koşul E, port dışında iki sayacı da çıkardığı için portun etkisini tek başına ayırmaz; fark "port + sayaçlar" olarak yorumlanır.

## Ek kontroller: sonuçlar (26.10.2026)

### 1. Kaçışların eşi

XAI-3 aynı ayarlarla yeniden koştu; önceki sayıların hepsi aynı çıktı. Görülmemiş saldırı gruplarının tamamı, bilinen eğitim trafiğindeki en yakın satır (ölçekli uzay):

| Aile · grup | n | Uzaklık medyanı | Birebir eş | En yakın eş BENIGN | Birebir eşlerde BENIGN |
|---|---|---|---|---|---|
| BRUTEFORCE · alarm alan | 1484 | 0,003 | %12 | %8 (DDOS %51, RECON %35) | %14 |
| BRUTEFORCE · kontrolde yakalanan | 326 | 0 | %21 | %90 | %85 |
| BRUTEFORCE · sessiz kaçan | 195 | 0 | %27 | **%96** | **%98** |
| WEB · alarm alan | 2644 | 0,11 | %7 | %4 (RECON %54, DDOS %26) | %19 |
| WEB · kontrolde yakalanan | 340 | 0 | %19 | %89 | %87 |
| WEB · sessiz kaçan | 66 | 0 | %23 | **%76** | %53 (DDOS %27, BRUTEFORCE %20) |

**Yorum:**
- Üç grup üç farklı görünümde: **alarm alanlar başka bilinen saldırılara benziyor** (en yakın eş çoğunlukla DDOS/RECON; konsey "hangi saldırı?" diye ayrışıyor). **Kontrolde yakalananlar ve sessiz kaçanlar ise normal trafiğe benziyor** (en yakın eş %76–96 BENIGN).
- Sessiz kaçanların %23–27'sinin bilinen eğitim trafiğinde **birebir aynısı** var ve bunlar BRUTEFORCE'ta %98 BENIGN. Bu satırlar için paket düzeyindeki özelliklerle çalışan hiçbir deterministik dedektör saldırıyı işaretleyip normal eşini işaretlememeyi başaramaz. XAI-3'ün 4. maddesi ("kaçışlar normal trafikle ayırt edilemez") birebir eşler için doğrulandı.
- Dikkat: kontrolde **yakalananların** da en yakın eşi çoğunlukla BENIGN (%89–90). Yani yakalanan ile kaçan arasındaki fark "normal eşi var mı" değil; enerji kontrolü normal trafiğin daha az rastlanan görünümlerini işaretliyor gibi görünüyor (eşin sıklığı ölçülmedi). Bunun bedeli, aynı görünümdeki normal trafiğin de analiste gitmesi (analist yükü).

### 2. Portsuz bekçi (koşul E)

`outputs/dnn_edgeiiot/two_signal/two_signal_E_hepsi_cikarildi.json`, kayıt `logs/log_two_signal_E.txt`. Ana kontrol `tabm_energy`, 5 aile ortalaması, tohum 42:

| q | C: sessiz kaçış (kontrolsüz → kontrollü) | C: normal trafik analiste | E: sessiz kaçış (kontrolsüz → kontrollü) | E: normal trafik analiste |
|---|---|---|---|---|
| %0,5 | %2,81 → %2,52 | %0,4 | %2,38 → %2,38 | **%0** |
| %1 | %2,81 → %2,23 | %0,8 | %2,38 → %2,38 | **%0** |
| %2 | %2,81 → %1,71 | %1,5 | %2,38 → %2,38 | **%0** |
| %5 | %2,81 → %0,75 | %3,2 | %2,38 → %2,38 | **%0** |
| %10 | %2,81 → %0,09 | %6,0 | %2,38 → %0,74 | %4,6 |

Aile başına kontrolsüz sessiz kaçış, C → E: DDOS %0,05 → %0,8; RECON %0,05 → %0,1; WEB %2,3 → **%10,8**; BRUTEFORCE **%11,6** → %0,1; MALWARE %0 → %0,05.

**Yorum:**
1. **Portsuz koşulda enerji kontrolü q ≤ %5'te hiç çalışmıyor:** analiste giden normal trafik tam %0 ve sessiz kaçış hiç azalmıyor. Neden: kalibrasyondaki normal trafiğin enerji skorlarında çok büyük bir **eşitlik (bağ)** var. Portlar çıkınca birçok normal paket özellik uzayında birebir aynı oluyor, dolayısıyla skorları da aynı. (1 − q) yüzdeliği bu ortak değere denk geliyor ve "eşikten büyük" kuralı hiçbir satırı işaretlemiyor. Aynı plato diğer kontrol skorlarında da görülüyor (ör. kNN'de q = %5 ve %10 aynı sonuç). q = %10'da eşik bağın üstüne çıkınca kontrol yeniden çalışıyor (%2,38 → %0,74, analist yükü %4,6).
2. **Port sorusunun cevabı:** bekçinin q bütçesini kullanabilmesi, normal trafiği ince ayrıntıda sıralayabilmesine bağlı; koşul C'de bu ayrıntıyı büyük ölçüde (geçici) port numaraları sağlıyor. Port çıkınca bekçi düşük bütçede kör kalıyor, yüksek bütçede kısmen çalışıyor (q = %10'da kaçışın %69'unu durduruyor; C'de %97). XAI-2'deki "enerji kararının yarısından fazlası porta dayanıyor" bulgusuyla tutarlı. Koşul E sayaçları da çıkardığı için etki "port + sayaçlar" olarak okunmalı.
3. **Hangi saldırının normal göründüğü portlara bağlı:** port çıkınca BRUTEFORCE'un sessiz kaçışı neredeyse sıfırlanıyor (alarm da yalnız %5'ini yakalıyor; satırlar başka bir saldırı sanılıp ALERT alıyor), WEB'inki ise %2,3'ten %10,8'e çıkıyor. Ortalama benzer (%2,8 / %2,4), ama kaçışın hangi aileden geldiği değişiyor.
4. **Yöntem notu:** skor bağları, eşik kuralının bütçeyi gerçekleştirememesine yol açabiliyor; tezde ayrıca yazılır. Bağ durumunda rastgele seçim gibi bir düzeltme bütçeyi doldurur ama bağlı satırlar arasında ayrım yapamaz (birebir eş sorunu ile aynı kök).

## Derin öğrenme karşılaştırması: TabM'in topluluğu gerekli mi? Analiz planı (sonuçlardan ÖNCE yazıldı, 26.10.2026)

Soru: İki sinyal kuralındaki kazanç TabM'in **topluluk** yapısından mı geliyor, yoksa herhangi bir sinir ağı da aynısını yapar mı? Eşik yok; aşağıdakilerin tamamı raporlanır.

- **Kod:** `src/two_signal.py --classifier {TabM, MLP, MCDropout}`; karşılaştırma tablosu `src/dl_compare.py`.
- **Modeller** (aynı veri, koşul C, aynı bölme, aynı ön işleme, mimari, optimizasyon ve erken durdurma; tek fark belirsizliğin nasıl ölçüldüğü):
  - **TabM:** k = 32 üyeli verimli topluluk. Alarm = üye anlaşmazlığı (karşılıklı bilgi), kontrol = enerji. Sayılar mevcut 3 tohumlu koşudan (`outputs/dnn_edgeiiot/two_signal/`, `s1/`, `s2/`); AUROC ve macro-F1 kayıtlı satır dosyalarından aynı fonksiyonla hesaplanır.
  - **MLP:** aynı mimari, k = 1 (tek ağ). Anlaşmazlık tanımsız olduğu için alarm = MSP (1 − en yüksek olasılık; Hendrycks ve Gimpel, 2017), kontrol = enerji.
  - **MC-dropout:** aynı tek ağ (aynı tohumla aynı ağırlıklar), tahminde dropout açık, T = 32 geçiş (TabM'in k'sı kadar; Gal ve Ghahramani, 2016). Alarm = geçişler arası anlaşmazlık (aynı formül), kontrol = geçişlerin ortalama logitinden enerji.
- **Tohumlar:** model tohumu 42, 1, 2 (bölme sabit, seed 42). Ortalama ± standart sapma.
- **Raporlanan** (5 aile ortalaması ve aile başına):
  1. Alarm skorunun ve enerjinin AUROC'u (görülmemiş / bilinen test satırları).
  2. Bilinen test sınıflarında macro-F1 (sınıflandırma kalitesi).
  3. Kontrolsüz (yalnız alarm) sessiz kaçış.
  4. Enerji kontrolüyle q = %0,5 / 1 / 2 / 5 / 10'da sessiz kaçış, normal trafiğin analiste gitme oranı, yakalanan bilinmeyen oranı.
  5. Eğitim süresi (aile başına; donanım notuyla).
  6. TabM'e göre fark (MLP − TabM, MC-dropout − TabM), tohum başına hesaplanıp ortalama ± standart sapma: alarm AUROC ve q = %5'te sessiz kaçış. Üç tohumla anlamlılık testi yapılmaz; farkın tohumlar arası yönü raporlanır.
- **Yorum çerçevesi (önceden):** MC-dropout ≈ TabM ise topluluk etkisi tek ağla ucuza elde edilebiliyor; TabM belirgin iyiyse topluluk gerekçelendirilmiş olur; MLP ≈ TabM ise anlaşmazlık sinyali MSP ve enerjinin ötesinde bir şey katmıyor. Hangisi çıkarsa çıksın raporlanır.

## Derin öğrenme karşılaştırması: sonuçlar (26.10.2026)

Çıktı: `outputs/dnn_edgeiiot/dl_compare/` (`python src/dl_compare.py`), koşular `outputs/dnn_edgeiiot/two_signal/` (`*_mlp*`, `*_mcdropout*`; tohum 1 ve 2 `s1/`, `s2/`), kayıtlar `logs/log_two_signal_C_{mlp,mcdropout}[_s1,_s2].txt`. Koşul C, 5 aile ortalaması, 3 tohum ortalaması ± standart sapma, Kaggle GPU.

![TabM, MLP, MC-dropout](../../outputs/dnn_edgeiiot/dl_compare/fig_dl_compare_dnn_edgeiiot_C_seq_ack_yok.png)

| | TabM (k = 32) | MLP (k = 1, alarm MSP) | MC-dropout (T = 32) |
|---|---|---|---|
| Alarm AUROC | **0,862 ± 0,001** | 0,734 ± 0,011 | 0,844 ± 0,015 |
| Enerji AUROC | 0,744 ± 0,006 | 0,767 ± 0,007 | 0,767 ± 0,007 |
| Bilinen sınıflarda macro-F1 | 0,8748 | 0,8745 | 0,8743 |
| Alarmla yakalanan bilinmeyen | %49 | %10 | %44 |
| Kontrolsüz sessiz kaçış | %2,52 ± 0,25 | %4,23 ± 1,39 | **%1,77 ± 0,11** |
| q = %5: sessiz kaçış / analiste giden normal | %0,53 / %3,3 | %0,58 / %4,4 | **%0,15** / %4,3 |
| q = %10: sessiz kaçış / analiste giden normal | %0,08 / %6,2 | %0,07 / %6,7 | %0,05 / %8,5 |
| Eğitim süresi (aile başına) | ≈ 100–190 sn* | 30 ± 5 sn | 30 ± 5 sn (aynı ağ) |

\* TabM süresi bu koşularda kaydedilmemişti; Bilinmeyen Kararının Açıklanması (XAI-2) koşusunun kaydından (aynı ayarlar, Kaggle GPU; WEB ≈ 100 sn, BRUTEFORCE ≈ 190 sn). MC-dropout tahminde 32 geçiş yapar; tahmin maliyeti tek ağın yaklaşık 32 katı.

**TabM'e göre fark, tohum başına** (42 / 1 / 2): alarm AUROC MLP −0,129 / −0,117 / −0,139, MC-dropout −0,012 / −0,007 / −0,035; q = %5'te sessiz kaçış (yüzde puan) MLP −0,44 / +0,38 / +0,21, MC-dropout −0,67 / −0,01 / −0,47.

Aile başına alarm AUROC (TabM / MLP / MC-dropout): DDOS 0,78 / 0,66 / 0,76; RECON 0,88 / 0,61 / 0,83; WEB 0,88 / 0,82 / 0,86; BRUTEFORCE 0,87 / 0,81 / 0,87; MALWARE 0,90 / 0,77 / 0,90.

**Yorum:**

1. **Sınıflandırma için topluluk hiçbir şey değiştirmiyor:** bilinen saldırılarda macro-F1 üç modelde de 0,874–0,875.
2. **Görülmemiş saldırıyı ayırmak için "anlaşmazlık" türü belirsizlik gerekli:** tek ağın kendi güveni (MSP) çok daha zayıf (AUROC 0,73'e karşı 0,86; üç tohumda da) ve alarmla bilinmeyenlerin yalnız %10'unu yakalıyor (TabM %49). Bu, softmax güveninin bilinmeyen girdilerde aşırı emin olduğu bilinen bulguyla tutarlı.
3. **Ama anlaşmazlığı elde etmek için 32 üyeli TabM şart değil:** MC-dropout aynı tek ağla TabM ile MLP arasındaki AUROC farkının yaklaşık %86'sını kapatıyor (0,844; üç tohumda da TabM'den biraz düşük, −0,007 ile −0,035 arası).
4. **İki sinyal kuralında MC-dropout sessiz kaçışta TabM kadar ya da daha iyi:** kontrolsüz %1,8 (TabM %2,5); q = %5'te %0,15 (TabM %0,53), ama analiste giden normal trafik daha fazla (%4,3'e karşı %3,3). Eğrilere birlikte bakınca (figür, sol) MC-dropout aynı analist yükünde de daha az kaçırıyor; fark en çok BRUTEFORCE'tan geliyor (q = %5'te %0,5'e karşı %2,3). Bu sonradan yapılmış görsel bir okuma; ön kayıtlı karşılaştırma sabit q'da.
5. **Enerji kontrolü tek ağda biraz daha iyi ayırıyor** (AUROC 0,767'ye karşı 0,744): enerji topluluk ortalamasından değil, tek ağın logitlerinden daha keskin çıkıyor.
6. **Tez için sonuç:** yöntemin özü "anlaşmazlık alarmı + BENIGN enerji kontrolü" kuralı; TabM bunu sağlamanın iyi bir yolu, MC-dropout ise daha ucuz eğitimle benzer (alarmda biraz düşük, sessiz kaçışta biraz iyi) sonuç veren bir alternatif. Kural belirli bir modele bağlı değil.

## Tahmin süresi: TabM / MLP / MC-dropout, ölçüm planı (sonuçlardan ÖNCE yazıldı, 26.10.2026)

Soru: Derin öğrenme karşılaştırmasında MC-dropout'un eğitimi daha ucuz çıktı; peki **tahmin** (her paketin değerlendirilmesi) maliyeti nasıl? Bir IDS'te model bir kez eğitilir ama sürekli tahmin yapar. Eşik yok; aşağıdakilerin tamamı raporlanır.

- **Kod:** `src/inference_time.py`. WEB ailesi, koşul C, tohum 42. TabM: XAI-2'de kaydedilen model. MLP: aynı mimari, k = 1, aynı tohumla eğitilir.
- **Ölçülen:** yalnız ağın ileri geçişi (ön işleme üç modelde aynı); aynı 10.000 test satırı.
  - Toplu işlem: batch 8192, saniyede değerlendirilen satır.
  - Tek satır gecikmesi: batch 1, 200 satır, satır başına ms.
  - Parametre sayısı.
- **Modeller:** TabM (32 üye tek geçişte), MLP (tek geçiş), MC-dropout iki uygulamayla: (a) sıralı, 32 ayrı geçiş (karşılaştırmada kullanılan uygulama); (b) vektörel, her satır 32 kez çoğaltılıp tek geçişte.
- **Cihazlar:** Kaggle GPU ve CPU. Her ölçüm 5 kez, ısınma turundan sonra medyan.
- **Not:** süreler donanıma bağlı; anlamlı olan modeller arası oran.

## Tahmin süresi: sonuçlar (26.10.2026)

Çıktı: `outputs/dnn_edgeiiot/inference_time/inference_time_WEB_C_seq_ack_yok.json`, kayıt `logs/log_inference_time_WEB_C.txt`. Kaggle, GPU Tesla T4 ve CPU (2 iş parçacığı); 10.000 test satırı, 5 tekrarın medyanı (tekrarlar arası oynama < %2).

| | Parametre | GPU toplu (satır/sn) | GPU tek satır (ms) | CPU toplu (satır/sn) | CPU tek satır (ms) |
|---|---|---|---|---|---|
| TabM (k = 32, tek geçiş) | 655 bin | 88.000 | 0,64 | 2.300 | 1,15 |
| MLP (k = 1) | 483 bin | 1.965.000 | 0,66 | 132.000 | 0,51 |
| MC-dropout, sıralı (32 geçiş) | 483 bin | 53.000 | 21,3 | 1.500 | 18,1 |
| MC-dropout, vektörel (32 kopya tek geçişte) | 483 bin | 54.000 | 0,79 | 800 | 1,92 |

**Yorum:**
1. **Tahminde TabM, MC-dropout'tan her durumda daha hızlı:** toplu işlemde GPU'da 1,6 kat, CPU'da 1,5–2,8 kat; tek satır gecikmesinde vektörel MC-dropout'a göre 1,2–1,7 kat, sıralıya göre 16–33 kat. MC-dropout'un eğitimdeki avantajı (≈ 30 sn'ye karşı ≈ 100–190 sn) tahminde tersine dönüyor; bir IDS'te maliyetin çoğu tahminde.
2. **TabM'in 32 üyesi paylaşılan ağırlıklarla tek geçişte çalışıyor:** parametre sayısı tek ağın yalnız 1,35 katı.
3. **Belirsizliğin bedeli:** tek MLP, TabM'den toplu işlemde 22 (GPU) – 57 (CPU) kat hızlı; ama alarmı görülmemiş saldırıların yalnız %10'unu yakalıyor (TabM %49). Tek satır gecikmesinde fark küçük (0,5–1,2 ms), çünkü orada süreyi çağrı yükü belirliyor.
4. **Pratik not:** TabM, 2 iş parçacıklı CPU'da saniyede ≈ 2.300 paket değerlendiriyor; GPU'da ≈ 88.000. Yüksek hızlı ağlarda CPU'da paket örneklemesi ya da akış düzeyinde değerlendirme gerekebilir (gelecek çalışma).
5. **Derin öğrenme karşılaştırmasıyla birlikte sonuç:** TabM, alarmda en yüksek ve en kararlı ayırma gücünü (AUROC 0,862 ± 0,001) en düşük tahmin maliyetli belirsizlik yöntemiyle veriyor. MC-dropout eğitimi ucuz bir alternatif, ama tahminde daha pahalı.

## XAI sağlaması: kalan üç aile, plan (sonuçlardan ÖNCE yazıldı, 26.10.2026)

Bilinmeyen Kararının Açıklanması (XAI-2) ve Kaçışların Karşı-Olgusal Açıklaması (XAI-3, eş kontrolü dahil) ilk olarak yalnız BRUTEFORCE ve WEB'de koştu. Aynı planlar, **hiçbir ayar değiştirilmeden**, kalan üç ailede (DDOS, RECON, MALWARE) tekrarlanır; amaç bulguların bu iki aileye özgü olup olmadığını görmek.

- Komutlar: `xai_unknown_decision.py --families DDOS,RECON,MALWARE --tag ek_aileler`, ardından `xai_escape_counterfactual.py` aynı ailelerle (çıktılar `*_ek_aileler.json`; ilk iki ailenin dosyaları değişmez).
- Aynı ölçümler raporlanır. Beklenen sınırlılık: bazı gruplar küçük ya da boş olabilir (ör. MALWARE'de sessiz kaçış %0); grup boşsa o ölçüm "yok" olarak yazılır. Sessiz kaçanı olmayan ailede XAI-3 ve eş kontrolü atlanır.
- Karşılaştırılacak sorular: (1) enerji açıklamasının sadakati (SHAP ≫ rastgele) diğer ailelerde de geçerli mi; (2) anlaşmazlık için silme testindeki bulanıklık tekrarlanıyor mu; (3) enerji kararında port payı; (4) sessiz kaçanlar yine kıl payı mı ve en yakın eşleri yine normal trafik mi.

## XAI sağlaması: sonuçlar (26.10.2026)

Çıktılar `outputs/dnn_edgeiiot/xai_unknown_decision/*_ek_aileler.*` ve `outputs/dnn_edgeiiot/xai_escape_counterfactual/*_ek_aileler.*`, kayıtlar `logs/log_*_C_ek_aileler.txt`. Ayarlar ilk iki aileyle aynı; üç ailede de yeniden eğitilen TabM dss_guard'daki ile birebir aynı (uyum 1,0).

**Bilinmeyen Kararının Açıklanması (XAI-2), beş ailenin tamamı** (her grupta 50 satır):

| Aile | Enerji: göreli düşüş k = 5, SHAP / rastgele | Enerji: SHAP daha iyi | Anlaşmazlık: SHAP daha iyi | Anlaşmazlık: SHAP sırasıyla silmede skor düşüyor mu? | Enerjide port payı |
|---|---|---|---|---|---|
| BRUTEFORCE | %84 / %10 | %100 | %72–94 | alarm alanda ilk 3 adımda evet, sonra hayır; normalde hayır | %45–60 |
| WEB | %103 / %7–9 | %100 | %84–100 | hayır (skor artıyor) | %62–65 |
| DDOS | %86–89 / %5–9 | %100 | %94–98 | alarm alanda evet (k ≥ 2); normalde hayır | %62–73 |
| RECON | %83–84 / %0–5 | %100 | %92–100 | alarm alanda hayır; normalde evet (k ≥ 2) | %51–59 |
| MALWARE | %87–88 / %4–5 | %100 | %90–100 | alarm alanda evet; normalde hayır | %45–48 |

(Enerji grupları: kontrolde yakalanan bilinmeyen ve kontrolle analiste giden normal trafik; anlaşmazlık grupları: alarm alan bilinmeyen ve alarmla analiste giden normal trafik. Tüm Wilcoxon p < 1e-7.)

**Kaçışların Karşı-Olgusal Açıklaması (XAI-3) ve eş kontrolü:** DDOS ve MALWARE'de sessiz kaçan **yok**, RECON'da **1** satır (10.904 bilinmeyenden). Bu ailelerde karşı-olgu analizi yapılacak örnek yok; planda öngörüldüğü gibi atlandı (sessiz kaçanı olmayan ailede eş kontrolü de atlanıyor). RECON'da eş kontrolü: kontrolde yakalanan 66 bilinmeyenin en yakın eşi %100 BENIGN (birebir eş %26); alarm alan 7.617 bilinmeyenin en yakın eşi çoğunlukla başka bir saldırı (WEB %83, DDOS %15).

**Yorum:**
1. **Enerji açıklamasının sadakati beş ailede de tekrarlandı:** SHAP'ın gösterdiği 5 özellik skorun tabanı aşan kısmının %83–103'ünü geri alıyor, rastgele 5 özellik %0–10'unu; 500 satırın 500'ünde SHAP daha iyi. Bu bulgu artık iki aileye değil, bekçinin genel davranışına ait.
2. **Anlaşmazlık açıklaması her ailede rastgeleden iyi (%72–100), ama silme testindeki bulanıklık ailelere göre değişiyor:** bazı gruplarda SHAP sırasıyla silmek skoru düşürüyor (DDOS ve MALWARE'de alarm alan bilinmeyenler), bazılarında artırıyor. Sınırlılık geçerli: bu skor için silme testi güvenilir bir mutlak ölçü değil.
3. **Port bağımlılığı beş ailede de var:** enerji kararında en önemli özellik her ailede `tcp.dstport`, payı %45–73.
4. **Sessiz kaçış neredeyse yalnız BRUTEFORCE ve WEB'de:** diğer üç ailede DSS + bekçi altında sessiz kaçan 0–1 satır. XAI-3'ün bulguları (kıl payı kaçış, yük taşımayan paketler, normal ikiz) bu iki aileye ait; genelleme bu çerçevede yapılmalı.
5. **Eş kontrolündeki üç grup ayrımı RECON'da da tekrarlandı:** kontrolde yakalananlar normal trafiğe, alarm alanlar başka saldırılara benziyor.

## Canlı demo, 2. adım: çıkarıcı ve doğrulaması (plan, 29.10.2026; sonuçlardan önce yazıldı)

- **Çıkarıcı:** `src/demo/extractor_dnn_edgeiiot.py`. tshark ile 34 özellik (manifest sırası; çalışırken manifest ile denetlenir)
  ve gösterim alanları (çerçeve no, zaman, IP'ler, protokol). Normalleştirme 1. adımla aynı. Model girdisi `model_matrix`:
  koşul C'nin 32 sütunu, eğitim sırasıyla. `dns.qry.name` metin kuralı şimdilik "zero" (geçici; aşağıdaki sonuca göre kesinleşir).
- **Doğrulama:** `src/demo/validate_extractor_dnn_edgeiiot.py`, 8 PCAP (XSS, SQL_injection, Uploading, Password, Port_Scanning,
  DDoS_TCP, iki normal cihaz), her biri en fazla 300.000 paket, DNN dosyasındaki aynı etiketli satırlarla:
  1. Asıl ölçü: bizim satırlarımızın DNN'de aynı etiketle birebir karşılığı (DNN bir örneklem olduğundan bu yön).
  2. Paket türüne (tcp/udp/icmp/arp) ve IP çiftine göre eşleşmeyenler: yazarların paket seçimi kuralını bulmak için.
  3. `dns.qry.name`: DNN'deki değer kümesi (etiket başına) ve bizdeki metin değerleri yan yana.
- **Karar kuralları (önceden):**
  - Paket seçimi: eşleşmeyenler tek bir paket türünde (ör. UDP) ya da belirli IP çiftlerinde toplanıyorsa ve o türün bütün
    etiketlerde DNN'de karşılığı yoksa, demoda aynı süzgeç uygulanır. Bir etikette (ör. DDoS_UDP) o tür eğitimde varsa süzgeç
    tür bazında değil IP bazında kurulur ya da hiç uygulanmaz; seçim tezde yazılır.
  - `dns.qry.name`: DNN'de yalnız 0 varsa "zero"; 0/1 ise "present"; uzunluğa benzer tam sayılar ise "length"; başka bir
    kodlama ise (ör. kategori numarası) eşleme tablosu çıkarılır ya da alan demoda sabit tutulup sınırlama olarak yazılır.
  - Etiket başına asıl ölçü düşükse (eşleşmeyenler bir türde toplanmıyorsa) o etiketin PCAP'i demoda kullanılmaz.

**Sonuç, ilk koşu (29.10.2026; 34 özellik, tüm paketler).** Çıktı `outputs/dnn_edgeiiot/demo/validate_extractor.{json,log}`.

| PCAP (etiket) | Okunan paket | Bizim satırların DNN'de karşılığı | DNN satırlarının bizde | UDP'nin DNN'de karşılığı |
|---|---|---|---|---|
| XSS | 16.215 (tamamı) | %98,2 | **%100** | %0 (298 paket) |
| SQL_injection | 51.228 (tamamı) | %99,95 | **%100** | %0 (25) |
| Uploading | 37.644 (tamamı) | %99,97 | **%100** | %0 (9) |
| Password | ilk 300.000 | %56,8 | – | %0 (197) |
| Port_Scanning | 23.329 (tamamı) | %55,3 | %57,2 | %0 (565) |
| DDoS_TCP | ilk 300.000 | %11,9 | – | (UDP yok) |
| Normal · Distance | ilk 300.000 | %51,3 | – | %0 (99) |
| Normal · Temperature_and_Humidity | ilk 300.000 | %98,0 | – | %0 (6.082) |

- **Açık nokta 1, paket seçimi → karar: UDP atılır.** UDP paketlerinin 8 PCAP'in hiçbirinde DNN'de karşılığı yok; eşleşmeyenlerin
  büyük kısmı SSDP (239.255.255.250), yayın ve mDNS gibi arka plan trafiği. Önceden yazılan kurala göre süzgeç uygulanır.
- **Açık nokta 2, `dns.qry.name` → karar: "zero".** DNN dosyasında modelin kullandığı bütün etiketlerde değer 0 (Normal'de %99,89; kalan
  %0,11 0,00004 gibi anlamsız küçük sayılar, büyük olasılıkla başka alandan kayma). 0 dışı değerler yalnız hizasız DDoS_UDP ve MITM
  satırlarında. Yazarlar alan adını kaydetmemiş; bizdeki metin → 0 kuralı doğru.
- **WEB ailesi birebir:** demoda "görülmemiş saldırı" olarak oynatılacak üç PCAP'te DNN satırlarının tamamı çıkarımımızda var.
- **Diğerlerinde düşük oran:** dağılım farkı neredeyse yalnız `tcp.ack` ve `tcp.seq`'te (Port_Scanning `tcp.ack` TVD 0,44, diğer alanlar
  ≤ 0,03; DDoS_TCP `tcp.ack` 0,58, `tcp.dstport` 0,30). Bu iki alan bağlantıya özgü sayaç ve ana koşul C'de modele girmiyor. Ayrıca DNN
  dosyası bir örneklem olduğundan, ilk 300 bin paketi okunan büyük PCAP'lerde neredeyse benzersiz vektörlerin DNN'de bulunmaması beklenir.

**Sonradan eklenen analiz (ilk sonuçlardan sonra tanımlandı, 29.10.2026):** aynı karşılaştırma modelin gerçekten gördüğü 32 özellikte
(koşul C) ve UDP süzgeciyle tekrarlanır (`model_input_C_no_udp`). Karar kuralı aynı; değerlendirme bu sonuca göre yapılır, ilk koşunun
sayıları da raporda kalır.

**Sonuç, model girdisi (koşul C, 32 özellik, UDP atıldı; 29.10.2026):**

| PCAP (etiket) | Okunan paket | Bizim satırların DNN'de karşılığı | DNN satırlarının bizde | TVD > 0,01 |
|---|---|---|---|---|
| XSS | tamamı | %99,99 | **%100** | yok |
| SQL_injection | tamamı | %100 | **%100** | yok |
| Uploading | tamamı | %100 | **%100** | yok |
| Port_Scanning | tamamı | %99,1 | **%100** | yok |
| Password | ilk 300.000 | %68,4 | – | yalnız `tcp.dstport` (0,16) |
| DDoS_TCP | ilk 300.000 | %69,7 | – | yalnız `tcp.dstport` (0,30) |
| Normal · Temperature_and_Humidity | ilk 300.000 | %99,98 | – | (DNN Normal tüm cihazlardan; karşılaştırılamaz) |
| Normal · Distance | ilk 300.000 | %93,7 | – | (aynı) |

**Değerlendirme (önceden yazılan kurala göre):** tamamı okunan dört saldırı PCAP'inde DNN satırlarının tamamı model girdisinde birebir
var; ilk koşudaki düşük oranlar `tcp.seq`/`tcp.ack`'tan geliyordu. Yalnız ilk 300 bin paketi okunan büyük PCAP'lerde (Password,
DDoS_TCP) tek farklı alan `tcp.dstport`: DNN satırları kaydın tamamından örneklenmiş, biz ise kaydın başından bir zaman dilimi
okuduk; dönüş yönündeki paketlerin hedef portu saldırganın geçici portu ve kayıt boyunca değişiyor. Bu bir çıkarım farkı değil
örnekleme farkı olarak yorumlanır (tam kayıt okunmadığı için kesin kanıt değil; tezde böyle yazılır). Demoda kullanılacaklar:
WEB (XSS, SQL_injection, Uploading), RECON (Port_Scanning), BRUTEFORCE (Password), DDOS (DDoS_TCP) ve normal trafik olarak
Temperature_and_Humidity. MALWARE PCAP'leri (Backdoor, Ransomware) sınanmadı; demoda kullanılacaksa önce aynı doğrulama.
ICMP paketleri bu PCAP'lerde az ve DNN'de karşılıksız (Port_Scanning 35, Temperature 7); eğitimde ICMP satırları DDOS'ta var
olduğu için süzgece alınmaz.

## Canlı demo, 3. adım: kullanım modeli ve bağlantı kuralı (29–31.10.2026)

**Kullanım modeli (yalnız demo; tezin deney sayıları bunu kullanmaz):** asıl deneyin paketiyle yerelde gerçek normal trafik
(Temperature_and_Humidity) paketlerinin %51'i ALARM aldı. Teşhis: ağın en sık normal paket tipleri (MQTT sunucusuna boş ACK, SYN,
CONNECT, PUBLISH, DISCONNECT) tekrar silme ve çakışma temizliği yüzünden eğitim verisinde neredeyse yok
(`outputs/dnn_edgeiiot/demo/label_noise_check.json`). Kural ve sınırlılık `src/demo/usage_data_dnn_edgeiiot.py` başında; paket
`outputs/dnn_edgeiiot/demo/bundle_usage/`. Bu verideki test sayıları sızıntılıdır, başarı ölçüsü değildir.

**Bağlantı kuralı (sonradan tasarlandı, 30.10.2026):** bağlantı = protokol + sırasız uç noktalar. Bir bağlantı analiste gider
⇔ içerik taşıyan (tcp.len > 0) bir paketi NORMAL değilse VEYA herhangi bir paketi SALDIRI ise. Boş pakete verilen ALARM/KONTROL
tek başına saymaz. Paket kararları değişmez; kural raporlamadır (`src/demo/replay_dnn_edgeiiot.py`). Kural üç PCAP'e
(Temperature, Port_Scanning, XSS) bakılarak kuruldu; sonra **kurala bakılmadan seçilen** PCAP'lerde sınandı.

Ölçüm: Mac, tshark 4.6.9, kullanım modeli, WEB senaryosu (WEB ailesi eğitimde yok), her PCAP'in ilk 20.000 paketi, UDP atılır.

| PCAP | Rol | Bağlantı | Paket düzeyi analiste/durdurulan | Kural: analiste giden / fark edilen bağlantı | İçerikli bağlantılarda |
|---|---|---|---|---|---|
| Temperature_and_Humidity | normal, tasarım | 1.318 | %9,53 analiste | **%0,23** | %0,25 |
| Port_Scanning | bilinen, tasarım | 10.971 | %95,44 durdurulan | %77,83 | (içerikli bağlantı yok) |
| XSS | görülmemiş, tasarım | 1.889 | %81,62 durdurulan | %60,88 | **%100** |
| SQL_injection | görülmemiş, sınav | 1.727 | %99,95 durdurulan | %99,02 | **%100** |
| Uploading | görülmemiş, sınav | 4.203 | %90,27 durdurulan | %79,80 | **%100** |
| Password | bilinen, sınav | 1.802 | %99,90 durdurulan | %98,45 | **%100** |
| DDoS_TCP | bilinen, sınav | 11.639 | %99,99 durdurulan | %99,97 | **%100** |
| Distance | normal, sınav | 1.257 | %0,01 analiste | **%0,16** | %0,16 |
| Heart_Rate | normal, sınav | 1.203 | %11,74 analiste | **%0,00** | %0,00 |
| Flame_Sensor | normal, sınav | 1.256 | %5,96 analiste | **%0,08** | %0,08 |
| Sound_Sensor | normal, sınav | 1.259 | %0,00 analiste | **%0,00** | %0,00 |
| Soil_Moisture | normal, sınav | 1.193 | %0,04 analiste | **%0,17** | %0,17 |
| Water_Level | normal, sınav | 1.258 | %14,21 analiste | **%0,40** | %0,40 |
| phValue | normal, sınav | 1.180 | %7,64 analiste | **%0,25** | %0,26 |
| IR_Receiver | normal, sınav | 1.279 | %20,41 analiste | **%0,16** | %0,16 |
| Modbus | normal, sınav | 524 | %80,08 analiste | **%12,02** | %41,45 |

**Değerlendirme:** sınav PCAP'lerinde saldırı tarafında içerik taşıyan bağlantıların tamamı fark edildi (görülmemiş SQL_injection
ve Uploading dahil); fark edilmeyenler yalnız içerik taşımayan bağlantılar (ör. Uploading'de 4.203 bağlantının 3.146'sı). Kural
olmadan "en az bir paketi işaretli" ölçüsüyle normal bağlantıların Water_Level'da %94,9'u, IR_Receiver'da %88,0'i analiste
gidiyordu; kuralla dokuz normal cihazın sekizinde ≤ %0,40. Port taramasında içerik yok; kural yalnız SALDIRI kararıyla çalışır
(%77,8 bağlantı) — kuralın en zayıf yeri.

**Modbus istisnası (teşhis 31.10.2026, `src/demo/check_normal_coverage_dnn_edgeiiot.py`,
`outputs/dnn_edgeiiot/demo/normal_coverage_Modbus.json`):** PCAP'in ilk 20 bin paketinin 13.313'ü Modbus; DNN dosyasındaki
1.615.643 NORMAL satırın yalnız 150'si Modbus, kullanım örnekleminin 40.000 NORMAL satırının 6'sı. İçerikli paketlerin eğitim
verisinde birebir karşılığı %1,13; `mbtcp.trans_id` (sayaç) çıkarılınca %1,19 — sayaç hipotezi reddedildi, sebep veri eksikliği.
En sık 8 içerikli paket tipinin hiçbiri ham veride yok. Model için Modbus görülmemiş bir cihazdır; analiste sorması açık küme
davranışıyla tutarlıdır. Sınırlılık olarak yazılır: sistem sahadaki her cihazın normal trafiğini eğitimde görmelidir.
Yan bulgu: Modbus cevaplarında `tcp.dstport` istemcinin geçici portu (ör. 63846); oturuma özgü değer, kimlik benzeri davranabilir.

## Canlı demo, XAI-3 ikiz kontrolü: havuz belirsizliğinin etkisi (#15). Analiz planı (sonuçlardan ÖNCE yazıldı, 04.12.2026)

**Neden:** Demo analist kartındaki ikiz kontrolü, uyarı veren paketin 32 özellikli vektörünün kullanım modelinin eğitim
(fit) satırlarında birebir bulunup bulunmadığını söyler. Mac'te veri seti yok; eğitim havuzunun özeti Kaggle'da yeniden
kurulmalı. Yeniden kurulum 29.10 paketinin (demo_bundle_usage) havuzunu vermedi: 353.159 ≠ 352.270 satır. Ham, atılan ve
yeniden etiketlenen satır toplamları aynı; aynı kod (usage_data_dnn_edgeiiot.py, 47a25f4) ve aynı sürümler (pandas 2.3.3,
numpy 2.1.3, sklearn 1.6.1; Kaggle'da doğrulandı). Fark, en sık iki etiketi EŞİT olan vektörlerde kazanan etiketin seçimi
(beraberlik). Beş aday beraberlik kuralının hiçbiri paketin parmak izini (ince etiket sayıları, ilk 20 etiket geçişi,
örneklem, tekil vektör; `outputs/dnn_edgeiiot/demo/bundle_usage_data_stats_2910.json`) tutmadı (`usage_pool_diagnose.json`):
örneklem 345.671–354.217 arasında değişiyor, paketinki (352.270) bu aralıkta. Paket büyük olasılıkla dosyanın commit
edilmemiş ara sürümüyle üretildi (paket 16:03, commit 18:20 TSİ); o sürüm geri getirilemiyor.

**Soru:** Bu belirsizlik ikiz kontrolünün cevabını değiştiriyor mu? Paketin havuzu, aynı veri ve kodla kurulan ve yalnız
beraberlik bozuluşuyla (ve onun örneklemeye etkisiyle) ayrışan havuzlar ailesinin bir üyesi. Beş aday havuzda cevaplar aynıysa
paketin havuzunun da aynı cevabı vermesi beklenir; değişiyorsa referans güvenilmezdir.

**Yöntem:** WEB senaryosu (demo senaryosu). Beş beraberlik kuralının (value_counts, alpha_first, alpha_last, first_seen,
last_seen) her biriyle WEB modelinin fit havuzu kurulur, ikiz referansı üretilir (`usage_pool_diagnose_dnn_edgeiiot.py
--build-rules`, Kaggle). Uyarı vektörleri: run 2 ile aynı 6 PCAP (Temperature, Water_Level, Heart_Rate, Password,
SQL_injection, Modbus; en fazla 20.000 paket), 29.10 paketinin WEB modeliyle, içerik taşıyan (tcp.len > 0) ve kararı ALARM ya
da KONTROL olan paketler: XAI-3'ün açıklayacağı paketler (`twin_sensitivity_dnn_edgeiiot.py`, Mac). Her tekil vektör için
her havuzda: (a) birebir eşi var mı, (b) varsa çoğunluk etiketi, (c) en yakın örneğin etiketi (sınıf başına örneklemde,
ölçekli uzaklık). Uyum: beş havuzda cevabın aynı olduğu tekil vektör oranı; paket ağırlıklı oran da raporlanır; ayrıca kaynak
(PCAP) başına.

**Başarı ölçütü (önceden):**
1. (a) eşi var / yok: tekil uyarı vektörlerinin en az %99'unda beş havuzda aynı.
2. (b) eşin etiketi: beş havuzda da eşi olan vektörlerin en az %99'unda aynı.
3. (c) en yakın örneğin etiketi: en az %95'inde aynı. Tutmazsa ikiz kartında en yakın örnek GÖSTERİLMEZ (yalnız birebir eş).

**Karar:** 1 ve 2 sağlanırsa bugünkü kodun havuzu (value_counts) "yaklaşık referans" olarak kullanılır; analist kartında ve
README'de "yaklaşık" diye belirtilir, model ve demo sonuçları değişmez. 1 ya da 2 sağlanmazsa ikiz kontrolü demoya eklenmez
ya da kullanım modeli yeniden eğitilir (o durumda: 15 PCAP'in yeniden oynatılması, bağlantı kuralı ve Modbus sonuçlarının
yeniden üretilmesi, bu bölümün güncellenmesi). Seçim sonuçtan sonra kullanıcıyla yapılır.

**Sınırlılık:** Beş kural olası beraberlik bozuluşlarının tamamı değildir; uyum paketin havuzu için kanıt değil, güçlü
gösterge sayılır.

### XAI-3 ikiz kontrolü, havuz belirsizliği: sonuçlar (04.12.2026; WEB senaryosu, 29.10 paketi, 6 PCAP; çıktı `outputs/dnn_edgeiiot/demo/twin_sensitivity_WEB.json`)

Uyarı paketi (içerikli ALARM/KONTROL) 15.665, tekil vektör 15.008: Modbus 13.225, SQL_injection 1.764, Password 11,
Temperature 4, Water_Level 4, Heart_Rate 0. Beş havuzun fit satırı 203.399–207.405, tekil vektörü 61.988–66.176.

| Ölçüt (önceden) | Gerekli | Sonuç | Durum |
|---|---|---|---|
| 1. Eşi var / yok beş havuzda aynı (tekil) | ≥ %99 | %99,95 (paket ağırlıklı %99,96) | sağlandı |
| 2. Eşin etiketi aynı (beş havuzda da eşi olanlar) | ≥ %99 | beş havuzda da eşi olan vektör YOK | **tanımsız** |
| 3. En yakın örneğin etiketi aynı | ≥ %95 | %55,6 | sağlanmadı |

Okuma:
- Uyarı vektörlerinin neredeyse hiçbirinin eğitimde birebir eşi yok: havuza göre %0–%0,02 (15.008'den 0–3 vektör).
  Ölçüt 1'deki yüksek uyum bu yüzden: cevap hemen her yerde "yok". Havuzlar 15.008 vektörün 7'sinde ayrışıyor
  (Modbus'ta 6, Temperature'da 1 / 4). Uyarıların eğitimde eşinin olmaması beklenen yönde: model bunları tanımadığı için
  analiste gönderiyor; Modbus (yeni cihaz) ve SQL_injection (görülmemiş aile) eğitimde yok.
- Ölçüt 2 ölçülemedi. Betiğin ilk koşusu bu durumu "sağlandı" yazdı (hatalı varsayılan); düzeltildi, artık "tanımsız".
  Plandaki karar kuralı ("1 ve 2 sağlanırsa") bu durumu öngörmüyordu: karar kullanıcıya bırakıldı.
- Ölçüt 3 sağlanmadı: en yakın eğitim örneğinin sınıfı havuza bağlı (sınıf başına örneklem de havuza göre değişiyor).
  Plana göre analist kartında en yakın örnek GÖSTERİLMEZ.

Öneri (karar kullanıcıda): tek "yaklaşık" havuz yerine beş havuzun referansı birlikte kullanılır; analist kartı "eşi yok
(5 olası havuzun 5'inde)", "eşi var (5/5)" ya da "belirsiz (k/5)" der. Belirsizlik gizlenmez; bu veride vektörlerin
%99,95'i "5'inde de yok". Model, eşikler ve demo sonuçları değişmez; yeniden eğitim gerekmez.

**Karar (kullanıcı, 04.12.2026):** beş havuzun referansı birlikte pakete girer (`<AİLE>/twin_refs/<kural>/twin_ref.npz`);
analist kartı uyarı paketi için "yenilik: bu trafik eğitimde hiç görülmedi (5 olası havuzun 5'inde birebir eşi yok)",
"eğitimde birebir eşi var (5/5)" ya da "belirsiz (k/5)" der; en yakın örnek gösterilmez; yeniden eğitim yok. Model, eşikler
ve demo sonuçları değişmez. Tek havuz denetimi (check_bundle) bu kullanımda yalnız özellik sırası ve bilinen sınıflara bakar
(havuzlar tanım gereği paketinkinden ayrışır).

### XAI-3 karşı-olgu vektörlerinin ikiz kontrolü: havuz belirsizliği. Analiz planı (sonuçlardan ÖNCE yazıldı, 04.12.2026)

**Neden:** XAI-3'ün ikiz kontrolü asıl olarak karşı-olgusal (değiştirilmiş) vektöre uygulanır: "önerilen değişiklikle
oluşan vektör eğitimdeki gerçek trafikte birebir var mı?" (değişiklik gerçekçi mi). Uyarı vektörlerinde ölçülen uyum
karşı-olgular için geçerli olmayabilir: karşı-olgu normal trafiğin yüzdeliklerine doğru çekildiği için eğitimdeki
vektörlere daha çok düşebilir, orada havuz farkı (beraberlik) daha çok etkiler.

**Karşı-olgu (demo):** analiste giden paketi NORMAL kararına döndüren en az değişiklik; açgözlü arama, tezdeki XAI-3 ile aynı
araç (her adımda değişmemiş bir özellik bilinen NORMAL eğitim trafiğinin %5 … %95 yüzdeliklerinden birine çekilir; paketin
`grid.npy`'si), yön ters: amaç pay m = max(anlaşmazlık payı, enerji payı, saldırı payı) ≤ 0 (saldırı payı = log en olası
saldırı sınıfı − log BENIGN; üçü de ≤ 0 ⇔ karar NORMAL). En fazla 6 adım. NORMAL'e ulaşamazsa en düşük payın vektörü.
Kod: `src/demo/xai_demo_dnn_edgeiiot.py` (replay ile aynı).

**Yöntem:** uyarı vektörleri önceki ölçümle aynı (WEB, 6 PCAP, içerikli ALARM/KONTROL, tekil). Karşı-olgu araması pahalı
olduğu için kaynak başına en fazla 1.500 tekil vektör (tohum 42, rastgele; daha azsa tamamı). Her karşı-olgu vektörü için beş
havuzda birebir eşi var mı; uyum = beş havuzda cevabın aynı olduğu oran (tekil); ayrıca NORMAL'e ulaşan karşı-olgu oranı,
adım sayısı ve kural başına eşi bulunan oran raporlanır.

**Başarı ölçütü (önceden):** karşı-olgu vektörlerinin en az %99'unda eşi var / yok cevabı beş havuzda aynı. Sağlanırsa XAI-3
kartında karşı-olgu için de "k/5" gösterimi kullanılır (replay `--twin-cf`). Sağlanmazsa karşı-olgunun ikiz kontrolü kartta
GÖSTERİLMEZ (yalnız değişiklikler ve ulaşılan karar). Etiket uyumu (beşinde de eşi olanlarda) bilgi için raporlanır.

### XAI-3 karşı-olgu vektörlerinin ikiz kontrolü: sonuçlar (04.12.2026; WEB, 29.10 paketi, 6 PCAP; çıktı `outputs/dnn_edgeiiot/demo/twin_sensitivity_cf_WEB.json`)

3.019 karşı-olgu (Modbus 1.500 ve SQL_injection 1.500 örneklem; Password 11, Temperature 4, Water_Level 4 tamamı); 62 sn.

| | Sonuç |
|---|---|
| Ölçüt: eşi var / yok beş havuzda aynı (≥ %99) | **%99,17, sağlandı (pay dar)** |
| Kural başına eşi bulunan karşı-olgu | %0,07 – %0,56 (uyarı vektörlerinde %0 – %0,02) |
| Beş havuzda da eşi olan | 0 (etiket uyumu tanımsız) |
| NORMAL'e ulaşan karşı-olgu | %52,1 (ortalama 2,2 değişiklik) |

Kaynak başına:

| Kaynak | n | Eşi var/yok uyumu | NORMAL'e ulaşan |
|---|---|---|---|
| Modbus (yeni cihaz) | 1.500 | %100 | %100 |
| SQL_injection (görülmemiş) | 1.500 | %99,07 | %3,5 |
| Password (bilinen) | 11 | **%0** | %100 |
| Temperature / Water_Level | 4 / 4 | %100 | %100 |

Okuma:
- Ölçüt sağlandı ama pay dar ve uyum yine büyük ölçüde "eşi yok" cevabının çokluğundan geliyor. Password'ün 11
  karşı-olgusunun HİÇBİRİNDE havuzlar anlaşmıyor: Password vektörleri beraberliğin en çok yön değiştirdiği bölgede
  (PASSWORD ↔ SQL_INJECTION yeniden etiketlemesi), normale çekilen vektör bazı havuzlarda eğitimde var, bazılarında yok.
  k/5 gösterimi bunu "belirsiz" diye gösterir; tek havuzlu bir gösterim burada yanlış kesinlik verirdi.
- Karar (plana göre): karşı-olgu için de k/5 gösterimi (replay `--twin-cf`).
- Yan bulgu (demo anlatısı için): yeni cihazın (Modbus) bütün karşı-olguları NORMAL'e ulaşıyor (normale birkaç değişiklik
  uzakta); görülmemiş saldırının (SQL_injection) yalnız %3,5'i 6 değişiklikte NORMAL'e dönüyor (normalden uzak). Örneklem;
  tezin XAI-3 sonuçlarının yerine geçmez.

## Canlı demo: olay (incident) düzeyi ve analist yükü. Analiz planı (sonuçlardan ÖNCE yazıldı, 04.12.2026)

**Neden:** Analist paneli bağlantı başına uyarı akıtıyor; Run 3'te SQL injection'ın 1.710 bağlantısı aynı saldırı. Gerçek bir
analist bağlantıyı değil olayı inceler. Karar, bağlantı kuralı ve model değişmez; yalnız analiste gidenlerin gruplanması.

**Olay kuralı** (`timeline_dnn_edgeiiot.incidents`):
- Anahtar: istemci IP, sunucu IP, sunucunun hizmet kapısı (bağlantının portu ≤ 49151 olan tarafı; ikisi de öyleyse küçüğü;
  arayüzdeki gösterimle aynı) ve kaynak (PCAP).
- Zaman: aynı anahtarlı bağlantılar KAYIT zamanına (sunum zamanı değil) göre sıralanır; bir bağlantı, aynı anahtarlı bir
  önceki bağlantının başlangıcından en fazla W = 60 sn sonra başlıyorsa aynı olaya girer (boşluk kuralı), yoksa yeni olay.
- Analiste giden olaylar analiste giden bağlantılardan (içerikli ALARM/KONTROL) kurulur; yalnız engellenen (SALDIRI) bağlantılar
  aynı kuralla "bilinen, otomatik durduruldu" olaylarına toplanır (kuyrukta özet).
- Kategori (sistemin gördüğüyle; gerçek etiket KULLANILMAZ): olayın bağlantılarından en az birinde SALDIRI kararı almış paket
  varsa "saldırı izi olan olay (kısmen otomatik durduruldu, kısmen tanınamadı)"; yoksa "saldırı izi olmayan tanımadık trafik
  (yeni cihaz olabilir)". Öncelik: saldırı izi olan > saldırı izi olmayan > bilinen (durduruldu).
  Düzeltme (kullanıcı, 04.12.2026, sonuçlardan önce): ilk taslak birinci kategoriye "tanınmayan saldırı" diyordu. Sistemin
  gözünden bilinen ve görülmemiş saldırılar neredeyse aynı (Run 3: Password %73,5 SALDIRI + %26,4 ALARM; SQL_injection
  %67,7 + %32,3): bu kural Password'ü de aynı kategoriye koyar. Ad, sistemin gerçekten ayırabildiğine göre değiştirildi.
  Kapı oltası sonucu ek bir ayırıcı olarak sonra değerlendirilir.
- Temsilci bağlantı: olaydaki en yüksek anlaşmazlık paylı analist bağlantısı; kartta onun XAI açıklaması gösterilir.
- Olay kararı (saldırı / yanlış alarm / kaynağı engelle / cihazı tanıt) olaydaki bütün uyarılara yazılır.

**Raporlanan (tanımlayıcı; başarı eşiği yok):** Run 3 (oynatma 3) için kaynak (rol) başına analiste giden bağlantı sayısı ve olay
sayısı yan yana, toplam ve normal / yeni cihaz / bilinen / görülmemiş ayrımında; bağlantı → olay sıkıştırma oranı; W'ye
duyarlılık (10, 60, 300 sn); kategori kuralının gerçek rolle uyumu: saldırı izi olan olayların kaçı saldırı kaynağından ve
bunların bilinen / görülmemiş dağılımı (iki tür AYRILAMAZ; karışma açıkça yazılır), saldırı izi olmayan olayların kaçı normal /
yeni cihaz kaynağından. Kod:
`src/demo/incident_load_dnn_edgeiiot.py --run 3` (Mac, veritabanı) → `outputs/dnn_edgeiiot/demo/incident_load_run3.json`.
**Beklenti (sınanacak, ölçüt değil):** saldırı kaynaklarında yük birkaç kat düşer (aynı saldırganın tekrarlayan
bağlantıları); Modbus kaydı 16 güne yayıldığı için orada olay sayısı bağlantı sayısına yakın kalabilir.

### Olay düzeyi ve analist yükü: sonuçlar (04.12.2026; Run 3, WEB senaryosu, 6 PCAP; çıktı `outputs/dnn_edgeiiot/demo/incident_load_run3.json`)

Analiste giden bağlantı ve olay, W = 60 sn (varsayılan):

| Kaynak (gerçek rol) | Analiste giden bağlantı | Analiste giden olay | Sıkıştırma | Engellenen bağlantı (olay) |
|---|---|---|---|---|
| Normal cihazlar (Temperature, Water_Level, Heart_Rate) | 8 | 4 | 2× | 0 |
| Yeni cihaz (Modbus) | 63 | 7 | 9× | 0 |
| Bilinen saldırı (Password) | 11 | 1 | 11× | 1.774 (1) |
| Görülmemiş saldırı (SQL_injection) | 1.698 | 1 | 1.698× | 1.710 (1) |
| **Toplam** | **1.780** (7.832 bağlantının %22,7'si) | **13** | **137×** | |

W duyarlılığı: W = 10 sn → 30 olay (görülmemiş 2, yeni cihaz 23); W = 60 sn → 13; W = 300 sn → 7 (normal 2, yeni cihaz 3).
Görülmemiş ve bilinen saldırı W'den bağımsız (tek saldırgan, sürekli bağlantılar); yeni cihaz W'ye duyarlı çünkü Modbus kaydı
16 güne yayılıyor (seyrek bağlantılar ayrı olaylara düşüyor).

Kategori × gerçek rol (W = 60):
- "Saldırı izi olan olay" 2: 1 bilinen (Password, 11 bağlantı) + 1 görülmemiş (SQL_injection, 1.698 bağlantı). Saldırı
  kaynağından gelme oranı %100; ama **bilinen ile görülmemiş saldırı bu kategoride karışıyor**, sistem ikisini ayıramıyor
  (beklendiği gibi; plan düzeltmesi). Analist ikisini aynı türde, kaynak ve kapıyla görür.
- "Saldırı izi olmayan tanımadık trafik" 11: 7 yeni cihaz (Modbus) + 4 normal cihaz (8 bağlantı; yanlış alarm). Normal /
  yeni cihaz kaynağından gelme oranı %100; saldırı bu kategoriye hiç düşmedi.
- Her iki yönde de kategoriler gerçek rolleri karıştırmadı; tek karışma beklenen bilinen ↔ görülmemiş karışması.

Arayüz eki (04.12.2026, kullanıcı): "saldırı izi olmayan" olaylar ikiye ayrılır: hizmet kapısı ağın ilk normal döneminde
(1. sahne) görüldüyse "bilinen cihazın tanımadık trafiği" (karar: bu trafiği normal say), görülmediyse "profilde olmayan cihaz"
(yeni cihaz olabilir; karar: cihazı tanıt). Kapı oltasının ön sürümü; tam port profili gelince değiştirilir. Bu ayrım yukarıdaki
sayıları değiştirmez (Run 3'te 4 normal cihaz olayı → bilinen cihaz, 7 Modbus olayı → profilde olmayan beklenir; doğrulanacak).

Okuma: bağlantı düzeyinde analist 1.780 kayıt görürdü; olay düzeyinde 13 (W = 60). Yükün çoğu tek bir görülmemiş saldırı
olayıydı. Kalan yük: 7 yeni cihaz olayı ("cihazı tanıt" ile kapanması beklenir, TODO D) ve 4 yanlış alarm olayı.
Beklenti (saldırı kaynaklarında yükün birkaç kat düşmesi) aşıldı: 11× ve 1.698×; Modbus'ta bağlantı sayısına yakın kalma
beklentisi W = 10'da doğru (2,7×), W = 60'ta değil (9×).

### "Cihazı tanıt" profili günceller (TODO D). Analiz planı (sonuçlardan ÖNCE yazıldı, 09.12.2026)

Soru: analist bir "profilde olmayan cihaz" olayında "cihazı tanıt" deyince, aynı cihazın sonraki tanımadık trafiği analiste
gitmeyi bırakıyor mu, ve bu kapı saldırıları gizliyor mu?

Kural (arayüz ve sunucu aynı kuralı uygular): "cihazı tanıt" kararı, olayın (sunucu IP, hizmet kapısı) çiftini o oynatmanın
profiline ekler; ekleme anı = kararın verildiği oynatma zamanı t*. Sonra başlayan (t > t*) ve **saldırı izi olmayan** olaylar
aynı (sunucu, kapı) çiftindeyse analiste gitmez; "profilde · otomatik kapandı" olarak Durduruldu sekmesinde görünür.
**Saldırı izi olan olay profil yüzünden asla kapanmaz** (profil bir izin listesi değil, yalnız tanımadık trafiği susturur).
t*'dan önce başlamış açık olaylar dokunulmadan kalır. Kayıt `profile_entries` tablosunda; prova için sıfırlanabilir.

Ölçüm (Run 3, W = 60, `incident_load_dnn_edgeiiot.py --teach-first`): ilk "profilde olmayan cihaz" olayında tanıtılmış gibi
t* = o olayın başlangıcı alınır; raporlanan: (1) yeni cihaz (Modbus) olaylarından kaç tanesi hâlâ analiste gider, (2) otomatik
kapanan olayların gerçek rolü, (3) kapanan saldırı izi olan olay sayısı.

Ölçüt: (a) Modbus'un sonraki olaylarının hepsi kapanır (7 → 1: yalnız tanıtılan olay); (b) otomatik kapanan olayların hepsi
Modbus kaynağından (gerçek rol yeni cihaz); (c) kapanan saldırı izi olan olay = 0 (kuralla zorunlu; yine de ölçülür).
(a) tutmazsa nedeni yazılır (ör. Modbus farklı sunucu / kapılara gidiyorsa profil (sunucu, kapı) değil cihaz düzeyinde
olmalı). Sınırlılık: profil (sunucu, kapı) anahtarlı, istemciden bağımsız; aynı hizmete giden tanımadık ama saldırı izi
olmayan başka bir istemci de susturulur. Tam port profili (TODO A) gelince anahtar onunla değiştirilir.

### "Cihazı tanıt" profili günceller: sonuçlar (09.12.2026; Run 3, W = 60; çıktı `outputs/dnn_edgeiiot/demo/teach_first_run3.json`)

Tanıtılan: olay #8, `192.168.0.128:502` (Modbus), t* = 90,0 sn (yeni cihaz sahnesinin başı). Modbus kaydının "profilde olmayan
cihaz" olayları İKİ ayrı Modbus sunucusuna gidiyor: `192.168.0.128:502` 5 olay, `192.168.7.55:502` 2 olay.

| Gerçek rol | Analiste giden olay (önce) | (sonra) |
|---|---|---|
| Normal cihazlar | 4 | 4 |
| Yeni cihaz (Modbus) | 7 | **3** |
| Bilinen saldırı | 1 | 1 |
| Görülmemiş saldırı | 1 | 1 |

Otomatik kapanan 4 olay, hepsinin gerçek rolü yeni cihaz (Modbus); kapanan saldırı izi olan olay 0.

Ölçüt: (a) **TUTMADI**: 7 → 1 beklendi, 7 → 3 oldu. Tanıtılan sunucunun sonraki 4 olayı kapandı (o sunucu için %100), ama
ikinci Modbus sunucusu (`192.168.7.55`) profilde olmadığı için 2 olayı kaldı. (b) tuttu (4/4 Modbus). (c) tuttu (0).
Neden: profil anahtarı (sunucu, kapı); planda önceden yazılan durum ("Modbus farklı sunuculara gidiyorsa profil cihaz
düzeyinde olmalı"). Okuma: kural güvenli (yalnız tanıtılan hizmet ve yalnız saldırı izi olmayan trafik susuyor) ama "bir
kez tanıt, cihaz susar" hikâyesi için anahtar dar.

Karar (09.12.2026, kullanıcı): kural DEĞİŞMEZ, anahtar (sunucu, kapı) kalır. Her yeni hizmet analiste bir kez sorulur;
Modbus'un iki sunucusu iki tanıtmayla kapanır (beklenen 7 → 2). Daha geniş anahtar (istemci, kapı) "cihaz her Modbus
sunucusuna gidebilir" iznini verirdi; güvenlik açısından dar anahtar tercih edildi. Sunum hikâyesi: "her yeni hizmet bir
kez sorulur, sonra susar".
Arayüz düzeltmesi (09.12.2026): t* arayüzde de tanıtılan olayın BAŞLANGICI alınır (ölçümle aynı). Önce kararın verildiği
oynatma anıydı; oynatma bittikten sonra verilen kararda hiçbir olay kapanmıyordu. Planın "ekleme anı = kararın verildiği
oynatma zamanı" cümlesinin yerine bu geçer; sonuç sayıları değişmez (ölçüm zaten olayın başlangıcıyla yapılmıştı).

### "Kaynağı engelle" (TODO C, 09.12.2026; tasarım notu, ölçüm yok)

Analist bir olayda "kaynağı engelle" deyince olayın istemci IP'si engelleme listesine girer (`profile_entries`, kind =
"block"; t* = olayın başı, "cihazı tanıt" ile aynı). Etki: (1) o istemciden t*'dan sonra başlayan analist olayları
"Kaynak engellendi · analist" olarak Durduruldu sekmesine geçer (modelin kendi durdurdukları değişmez); (2) ENGELLENDİ
sayacının altında "+N analist engelledi" = o istemcinin t*'dan sonra gelen, modelin durdurmadığı bağlantıları; (3)
topolojide kaynağın altında ENGELLİ, akışı gri ve ağ geçidine varmadan duruyor. GÖSTERİM: kayıttan oynatma, gerçek ağ
kontrolü yok. Not: Run 3'te Password ve SQL_injection aynı saldırgan IP'sinden (192.168.0.170); birini engellemek
ikisini de engeller (doğru davranış: aynı makine). Sunumda dürüst anlatım: Password engellenirse görülmemiş SQLi
"kaynak aynı olduğu için birlikte durdu"; "sistem SQLi'yi tanıdı" DEĞİL (bilineni sınırlamak bilinmeyeni de durdurdu). Ayrıca cihaz kartında "YENİ KAPI" satırında "Tanıt" butonu: olay
seçmeden hizmeti profile ekler (t* = hizmetin ilk görülmesi).

## Kapı oltası (port profili, TODO A): ön kontrol sonuçları (09.12.2026; Kaggle CPU, 24 PCAP tamamı, 2,2 GB, 12 dk; tablolar `outputs/dnn_edgeiiot/port_profile/precheck_tables.md`)

Tanımlayıcı; ölçüt yok (betik: `src/demo/port_precheck_dnn_edgeiiot.py`).

- Hizmet kapısı kuralı güvenilir: port kuralı (≤ 49151 olan taraf) SYN kuralıyla 21 TCP kaydında %99,9–100 uyuşuyor.
  İstisna: OS Fingerprinting %0 (SYN paketleri tuhaf portlara, tarama doğası gereği); orada servis tarafı belirsiz.
- Normal ağ: 10 cihazın her biri kendi alt ağında (192.168.0–8.x) bir MQTT aracısına (:1883) yayın yapıyor. Modbus kaydı
  `192.168.7.55:502` (%92), `192.168.7.55:5900` ve `192.168.0.128:502` kullanıyor. Normal TCP hizmetleri yalnız 12 (sunucu,
  kapı) çifti; kapı numarası olarak yalnız 1883, 502, 5900.
- `192.168.0.128` normal trafikte yalnız TCP 502 ve 1883 kullanıyor (UDP 5900). **Port 80 normal trafiğin HİÇBİR yerinde yok.**
- Saldırıların TCP hedefleri: DDoS_HTTP, DDoS_TCP, Password, Port_Scanning, SQL_injection, Vulnerability_scanner, XSS →
  `192.168.0.128:80` (%99–100); Uploading → `0.128:80` %62 + `192.168.0.170:3333` %38; Backdoor, Ransomware →
  `192.168.0.170:4321` (%100; 0.170 normal trafikte hiç yok). DDoS_UDP → `0.128` UDP kapı 0. DDoS_ICMP ve MITM'de TCP yok
  (ICMP / ARP; kapı oltasının kapsamı dışında).
- UDP arka planı (DNS 53, NTP 123, mDNS 5353, NetBIOS 137/138, SSDP 1900) hem normal hem saldırı kayıtlarında var; NTP
  sunucuları internette değişen adresler (normalde 9, saldırı kayıtlarında başka adresler).
- Sınırlılık (tez): OS Fingerprinting kaydında SYN kuralıyla port kuralı %0 uyuşuyor (tarama paketleri olağan dışı
  portlara); bu ailede hizmet tarafı belirsiz, kapı oltası sonucu dikkatle okunmalı.
- Okuma: (sunucu, kapı) profili Edge-IIoTset'teki TCP saldırılarının neredeyse tamamını "yeni kapı" diye yakalar; ama bunun
  nedeni büyük ölçüde test yatağı: kurban sunucunun 80'i normal kayıtlarda hiç kullanılmamış. Gerçek bir ağda web sunucusu
  normalde de 80'den hizmet verir. Bu yüzden deneyde "80 normalde de açık olsaydı" karşı-olgusu zorunlu.

## Kapı oltası: deney. Analiz planı (sonuçlardan ÖNCE yazıldı, 09.12.2026)

Soru: ağın normal döneminden öğrenilen hizmet profili, (1) normal trafiğin geri kalanında ne kadar yanlış alarm verir,
(2) saldırı ailelerinden hangilerini yakalar, (3) bu yakalamanın ne kadarı veri setinin bir izidir (80'in normalde kapalı olması)?

Veri ve bölme: 24 PCAP'in tamamı (Kaggle CPU, tshark). Birim = bağlantı (protokol + sırasız iki uç IP:port). Her normal
kayıt ZAMANA göre ikiye: ilk %50 (capinfos ile başlangıç/bitiş zamanı) profil, son %50 yanlış alarm testi. Bir bağlantı ilk
paketinin zamanına göre yarıya düşer. Profil ağ düzeyinde: 10 normal kaydın ilk yarılarının birleşimi.

Hizmet: TCP'de port kuralı (SYN kuralıyla uyum yukarıda); UDP'de aynı kural. TCP ve UDP her tabloda AYRI satır.

Profil türleri:
- **P1 (ana):** (protokol, sunucu IP, hizmet kapısı). Bağlantının hizmeti profilde yoksa → analiste.
- **P2:** (protokol, hizmet kapısı), sunucudan bağımsız (kapı ağın herhangi bir yerinde normalde açık mı).
- **NEG (negatif kontrol):** ham hedef (protokol, hedef IP, hedef port), paket başına, hizmet kuralı YOK (cevap paketlerinin
  hedefi istemcinin geçici portu). Bağlantının herhangi bir paketi profilde yoksa → analiste.
- **C80 (karşı-olgu):** P1 + `tcp 192.168.0.128:80` profile eklenir ("80 normalde de açık olsaydı").
- **Modbus yeni cihaz (ikincil):** P1 profili Modbus kaydı olmadan kurulur; Modbus'un ikinci yarısındaki bağlantıların
  yakalanma oranı (demodaki "yeni cihaz" sahnesinin tam veri karşılığı).

Ölçümler: normal ikinci yarıda yanlış alarm oranı (bağlantı başına; TCP, UDP ayrı; kayıt başına ve toplam); saldırı
kayıtlarında TCP bağlantılarının yakalanma oranı, aile başına. Saldırı kayıtlarındaki UDP bağlantıları çoğunlukla arka plan
(DNS/NTP/mDNS; yukarıda) olduğundan "yakalama" değil, ayrı satırda "saldırı kaydındaki UDP'nin profilde olmayan payı"
olarak raporlanır. Saldırı kaydındaki her TCP bağlantısı saldırı sayılır (TCP'nin %99–100'ü ana hedefe; Uploading iki hedef).
DDoS_ICMP ve MITM: kapsam dışı (kapısız), tabloda "—".

Ölçütler:
- K1: P1, TCP normal yanlış alarm ≤ %1 (toplam ve her kayıt).
- K2: NEG'in TCP yanlış alarmı P1'in en az 10 katı ve en az %10 (hizmet kuralının gerekliliği).
- K3 (öngörü, yazılı): P1'de TCP saldırı aileleri ≥ %95 yakalanır. C80'de 0.128:80'e giden aileler (DDoS_HTTP, DDoS_TCP,
  Password, Port_Scanning, SQL_injection, Vulnerability_scanner, XSS) ≤ %5'e düşer; Backdoor ve Ransomware ≥ %95 kalır;
  Uploading ≈ %38. Öngörü tutarsa tez iddiası: "kapı oltası yeni hedefe / yeni kapıya giden saldırıları (ör. MALWARE'in
  komuta kanalı) yakalar; tanıdık bir hizmete gelen saldırıyı (web) yakalamaz; Edge-IIoTset'teki yüksek oran test yatağının
  izi". Tutmazsa nedeni yazılır.
- UDP için ölçüt yok (tanımlayıcı); öngörü: P1 UDP yanlış alarmı NTP sunucuları değiştiği için %1'in üstünde, P2'de altında.
- Modbus: öngörü ≥ %95 yakalanır (yeni cihaz analiste sorulur; "cihazı tanıt" bunun için).

Sınırlılıklar: tek test yatağı; zaman bölmesi kayıt içi (kayıtlar farklı günlerde, aynı anda değil); saldırı kaydındaki TCP
bağlantılarının hepsinin saldırı olduğu varsayımı; UDP saldırı etiketsiz. TabM ile birleşim (kapı oltası VEYA model) bu
deneyde değil; Run 3 oynatma verisinde ayrıca, tanımlayıcı olarak raporlanır.

## Kapı oltası: deney sonuçları (10.12.2026; Kaggle Version #6, 24 PCAP tamamı; tablolar `outputs/dnn_edgeiiot/port_profile/port_profile_tables.md`)

Birim bağlantı. Normal kayıtlar zamanla ikiye: ilk yarı profil (P1 = 67 hizmet: 12 TCP, 55 UDP), ikinci yarı test.

**Normal trafiğin ikinci yarısında yanlış alarm (toplam):**

| Proto | Bağlantı | P1 (sunucu + kapı) | P2 (yalnız kapı) | NEG (ham hedef) | C80 |
|---|---|---|---|---|---|
| TCP | 6.493 | %0,08 (5) | %0,00 | %97,69 | %0,08 |
| UDP | 2.492 | %38,44 | %0,00 | %85,23 | %38,44 |

TCP'deki 5 yanlış alarmın hepsi Modbus kaydının ikinci yarısından (5/5 bağlantı; o hizmet ilk yarıda hiç görülmemiş).
UDP'de P1'in yanlış alarmı çoğunlukla Soil_Moisture'dan (942 bağlantının %99,58'i; değişen dış sunucular), P2'de %0.
Not: MQTT bağlantıları uzun ömürlü; bazı kayıtların ikinci yarısında çok az TCP bağlantısı var (Distance, Sound,
Water_Level 1'er), yani bağlantı başına oran kaba.

**Saldırı kayıtlarında TCP bağlantılarının yakalanması:**

| Saldırı | Aile | TCP bağlantı | P1 | C80 (80 normalde açık olsaydı) |
|---|---|---|---|---|
| DDoS_HTTP | DDOS | 12.114 | %100 | %0,01 |
| DDoS_TCP | DDOS | 1.176.006 | %100 | %0,11 |
| Password | BRUTEFORCE | 14.116 | %100 | %0,00 |
| Port_Scanning | RECON | 9.987 | %100 | %0,00 |
| SQL_injection | WEB | 4.383 | %100 | %0,00 |
| Vulnerability_scanner | RECON | 2.609 | %100 | %0,31 |
| XSS | WEB | 1.150 | %100 | %0,17 |
| Uploading | WEB | 7.580 | %100 | %74,87 |
| Backdoor | MALWARE | 833 | %100 | %100 |
| Ransomware | MALWARE | 573 | %100 | %100 |
| Fingerprinting | RECON | 135 | %100 | %100 |

TCP'siz: DDoS_UDP (UDP 2,9 M bağlantı, P1 ve C80 %100: hedef 0.128 UDP kapı 0), DDoS_ICMP ve MITM kapsam dışı
(MITM UDP'nin %4,4'ü profilde yok). Modbus yeni cihaz (profil Modbus'suz): ikinci yarının 5 TCP bağlantısının %100'ü
yeni; ama aynı profille diğer 9 kaydın TCP yanlış alarmı %2,31'e çıkıyor (Modbus kaydından öğrenilen bir hizmet diğer
kayıtlarda da kullanılıyor).

**Ölçütler:**
- K1 (P1 TCP yanlış alarm ≤ %1, toplam VE her kayıt): **TUTMADI**. Toplam %0,08 tutuyor; her kayıt koşulu Modbus'ta
  (5/5, %100) bozuluyor. Neden: zaman bölmesi; Modbus'un ikinci yarıda kullandığı hizmet ilk yarıda yok. Okuma:
  profil öğrenme dönemi her hizmeti görmezse o hizmet ilk kullanıldığında analiste gider (demodaki "cihazı tanıt" bunun
  için). Gerçek kurulumda öğrenme dönemi cihazın bütün işlevlerini kapsamalı.
- K2 (NEG ≥ 10 × P1 ve ≥ %10): **TUTTU** (%97,69 ve %0,08). Hizmet kuralı olmadan geçici portlar her bağlantıyı yeni yapar.
- K3a (P1'de her TCP ailesi ≥ %95): **TUTTU** (11/11 aile %100).
- K3b (C80'de 80'e giden 7 aile ≤ %5): **TUTTU** (%0,00–0,31).
- K3c (C80'de Backdoor ve Ransomware ≥ %95): **TUTTU** (%100, %100).
- Öngörü "Uploading C80 ≈ %38": TUTMADI, %74,87. %38 PAKET payıydı (ön kontrol); bağlantı sayısında 3333'e giden kısa
  bağlantılar çoğunlukta. Fingerprinting de C80'de %100 (öngörü yazılmamıştı; hedef 0.170, normalde yok).
- UDP öngörüsü (P1 > %1, P2 < %1): TUTTU (%38,44 ve %0,00).

**Okuma (tezin ana satırı):** Edge-IIoTset'te (sunucu, kapı) profili TCP saldırılarının %100'ünü %0,08 yanlış alarmla
yakalıyor; ama bunun neredeyse tamamı test yatağının izi: kurban sunucunun 80'i normal kayıtlarda hiç kullanılmamış.
"80 normalde de açık olsaydı" (C80) tanıdık hizmete gelen 7 aile (web, DDoS, Password, tarama) %0'a düşüyor; yeni bir
hedefe / kapıya giden saldırılar (Backdoor, Ransomware: 0.170:4321; Uploading'in 3333 kısmı; Fingerprinting) yakalanmaya
devam ediyor. Yani kapı oltası "yeni hedef / yeni kapı" saldırılarını (ör. kötü amaçlı yazılımın komuta kanalı) yakalar,
tanıdık bir hizmete gelen saldırıyı yakalamaz; o iş içeriğe bakan modelin (TabM). UDP'de sunucu adresi değişken (NTP,
DNS), orada yalnız kapı (P2) kullanılabilir. Sınırlılıklar: tek test yatağı; kayıt içi zaman bölmesi; saldırı kaydındaki
her TCP bağlantısı saldırı sayıldı; Fingerprinting'de hizmet tarafı belirsiz (SYN uyumu %0).

## Kapı oltası + TabM birleşimi (Run 3). Analiz planı (sonuçlardan ÖNCE yazıldı, 09.12.2026)

Soru (danışmanın hikâyesi): "ağ" (TabM) ile "olta"yı (kapı profili) birlikte kullanınca ne kazanılıyor, ne kaybediliyor?

Veri: Run 3 oynatması (WEB senaryosu, 6 PCAP, veritabanı; Mac). Birim = bağlantı, (kaynak, bağlantı anahtarı) başına bir kez
(arayüzün üç göstergesiyle aynı sayım). TabM yakaladı = engellendi (SALDIRI) VEYA analiste (içerikli ALARM/KONTROL).
Olta yakaladı = bağlantının hizmeti (sunucu IP, kapı; port kuralı) profilde yok. Kapısız birimler (TCP dışı tek paket)
oltaya görünmez (yakalanmadı sayılır, ayrıca sayısı verilir).

Profiller: R1 = oynatmanın 1. sahnesindeki (normal akış) hizmetler (demodaki profil); R2 = tam veri P1 (Kaggle deneyi
`port_profile.json`, normal kayıtların ilk yarıları; sonuç gelince). Her biri + C80 (`tcp 192.168.0.128:80` profilde).

Tablo (rol başına: normal / yeni cihaz / bilinen / görülmemiş): bağlantı; yalnız TabM; yalnız olta; ikisi birlikte (VEYA);
yalnız TabM'nin yakaladığı; yalnız oltanın yakaladığı; ikisinin de kaçırdığı. Normal rolde oranlar yanlış alarm.

Öngörü (yazılı): R1'de olta bilinen ve görülmemiş saldırı bağlantılarının ~%100'ünü yakalar (hepsi 0.128:80), birleşim
TabM'nin kaçırdığı 45 saldırı bağlantısını (3.529 − 3.484) kapatır; normal yanlış alarm TabM'ninkinden (%0,21) anlamlı
artmaz (normal cihazlar hep aynı 1883'ü kullanıyor). C80'de olta saldırıların ~%0'ını yakalar, birleşim = TabM (%98,7):
kazanç tamamen 80'in normalde kapalı olmasından gelir. Yeni cihaz (Modbus) bağlantılarının ~%100'ü oltada yeni
(TabM %12,0); bu "yakalama" değil "soru" (cihazı tanıt).
Ölçüt: (a) birleşimin normal yanlış alarmı ≤ %1; (b) C80'de birleşim kazancı (birleşim − TabM, saldırı rolleri) ≤ 1 yüzde
puan. (b) tutarsa tez iddiası: "olta, ağın tanımadığı yeni hedefe/kapıya giden trafiği tamamlar; tanıdık hizmete gelen
saldırıda ek kazanç yok". Tutmazsa nedeni yazılır.
Sınırlılık: tek oynatma, 6 PCAP, kayıt başına 20.000 paket; saldırı kaydındaki her bağlantı saldırı sayılır.

### Kapı oltası + TabM birleşimi: sonuçlar (09.12.2026; Run 3, profil R1 = 1. sahnenin 3 hizmeti; çıktı Mac'te `outputs/dnn_edgeiiot/port_profile/combo_run3.json`)

Bağlantı başına (parantez: rol içindeki oran). "Kapısız" = TCP dışı tek paket birimi (ARP vb.); oltaya görünmez.

| Rol | Bağlantı (kapısız) | TabM | Olta (R1) | TabM VEYA olta | Yalnız olta | İkisi de kaçırdı |
|---|---|---|---|---|---|---|
| Normal cihazlar | 3.779 (146) | 8 (%0,21) | 0 (%0,00) | 8 (%0,21) | 0 | 3.771 |
| Yeni cihaz (Modbus) | 524 (372) | 63 (%12,02) | 152 (%29,01) | 152 (%29,01) | 89 | 372 |
| Bilinen saldırı (Password) | 1.802 (28) | 1.774 (%98,45) | 1.774 (%98,45) | 1.774 (%98,45) | 0 | 28 |
| Görülmemiş saldırı (SQL_injection) | 1.727 (17) | 1.710 (%99,02) | 1.710 (%99,02) | 1.710 (%99,02) | 0 | 17 |
| **Saldırı toplam** | 3.529 (45) | %98,72 | %98,72 | %98,72 | 0 | 45 |

R1 + C80 (80 profilde): olta saldırılarda %0,00; birleşim yine %98,72 (yalnız TabM); normal ve Modbus satırları aynı.

Ölçüt: (a) birleşimin normal yanlış alarmı %0,21 ≤ %1: TUTTU (R1 ve C80). (b) C80'de birleşim − TabM = 0,00 puan ≤ 1:
TUTTU. Öngörü "olta TabM'nin kaçırdığı 45 saldırı bağlantısını kapatır": TUTMADI. Neden: 45 bağlantının hepsi kapısız
(bilinen 28, görülmemiş 17; ayrıca doğrulandı); kapısı olan her saldırı bağlantısını (hepsi 0.128:80) TabM zaten yakalamış.
Yeni cihaz öngörüsü kapılı bağlantılar için tuttu: kapılı 152 Modbus bağlantısının %100'ü oltada yeni (150 × 0.128:502,
2 × 7.55:502); 372 kapısız birim kapsam dışı.

Okuma (tez): bu oynatmada "ağ + olta" birleşiminin saldırı yakalamaya katkısı SIFIR; 80 normalde kapalı olsa da (R1) açık
olsa da (C80) aynı. Oltanın katkısı yeni cihazda: TabM'nin hiç sormadığı 89 Modbus bağlantısını "yeni hizmet" diye analiste
getiriyor (soru oranı %12 → %29), yanlış alarmı artırmadan (normal %0,21 aynı). İkisinin de kaçırdığı saldırılar kapısız
birimler (ikisi de içerik / kapı görmüyor). Sınırlılık: tek oynatma, 6 PCAP, kayıt başına 20.000 paket; R2 (tam veri P1)
Kaggle sonucundan sonra aynı betikle tekrarlanır.

R2 (tam veri P1, 12 TCP hizmet; 10.12.2026, `--full-profile .../port_profile_tables.md`): normal, bilinen ve görülmemiş
satırları R1 ile AYNI (yanlış alarm %0,21; saldırı %98,72; C80'de olta %0, birleşim = TabM; ölçüt (a) ve (b) tuttu).
Fark yalnız Modbus'ta: olta 152 → 2 bağlantı (%0,38). Neden: tam veri profili 10 normal kaydın HEPSİNİN ilk yarısından,
Modbus dahil; 0.128:502 profilde, yalnız 7.55:502'nin 2 bağlantısı yeni (deneydeki K1'in Modbus 5/5'iyle aynı hizmet).
Yani R2'de Modbus "yeni cihaz" değil, ağın tanıdık bir parçası; demodaki "yeni cihaz" sahnesi R1'e (1. sahne profili)
dayanır. Sonuç değişmiyor: saldırıda olta katkısı 0; oltanın katkısı yalnız profilde olmayan hizmetlerde.

## Zaman bölmesinde iki sinyal kuralı. Analiz planı (sonuçlardan ÖNCE yazıldı, 29.10.2026)

Soru: Tezin ana sonucu (iki sinyal kuralı; koşul C, q = %5'te sessiz kaçış %2,52 → %0,53) rastgele bölmeyle ölçüldü. Kapalı kümede
zaman bölmesi 34 özellikli modelin yanlış alarmını %0,01'den %3,9'a çıkarmıştı. Ana sonuç da "geçmişle eğitilip gelecekte
denenince" geçerli mi? (Dış incelemede önerildi; deney sonuç görülmeden tanımlanıyor.)

- **Kod:** `src/two_signal.py --split time --skip-cp` (ortak araç). Her ince etikette satırlar kayıt sırasına (CSV satır sırası;
  yükleyici örneklemden sonra sırayı korur) göre dizilir: ilk %80 eğitim havuzu, son %20 test. Kalibrasyon eğitim havuzunun
  her ince etikette **en son %10'u** (eşikler de "geçmişten" seçilir). LOFO, eşik tanımları, q değerleri ve TabM ayarları ana
  deneyle aynı. CP-TabM eğitilmez (ana yöntem değil; süre yarıya iner).
- **Koşul C, 5 aile, model tohumu 42 / 1 / 2.** Çıktı `outputs/dnn_edgeiiot/two_signal/two_signal_C_seq_ack_yok_time*.json`.
- **Raporlanan** (rastgele bölmenin aynı tohumlu sonuçlarıyla yan yana; 5 aile ortalaması ± tohum sapması ve aile başına):
  bilinen macro-F1; alarm AUROC; kontrolsüz sessiz kaçış; q = %1 / 5 / 10'da enerji kontrolüyle sessiz kaçış ve kontrolün
  analiste gönderdiği normal trafik; alarmın analiste gönderdiği normal trafik (toplam yük için).
- **Yorum çerçevesi (önceden):** q = %5'te enerji kontrolünün göreli azaltması (kontrolsüz → kontrollü sessiz kaçış) zaman bölmesinde
  de en az yarıya indirirse "kural zaman kaymasına dayanıklı" yazılır. Azaltma yarının altında kalırsa ya da analist yükü belirgin
  artarsa (kontrolün yükü %3,3'ün iki katından fazla) "zaman kaymasında zayıflıyor" yazılır ve aile bazında nedeni raporlanır.
  Mutlak sayılar (kaçış, yük) rastgele bölmeyle doğrudan aynı olmak zorunda değil: test kümesi farklı. Hangisi çıkarsa çıksın raporlanır.
- **Bilinen sınırlılık:** kayıt sırası gerçek zaman ekseni değil (`frame.time`'da tarih yok); her etiket ayrı kayıtlarda toplandığı için
  "zaman" etiket içi sıradır. Kapalı küme zaman bölmesi kontrolüyle aynı tanım.

### Zaman bölmesinde iki sinyal kuralı: sonuçlar (29.10.2026; koşul C, 5 aile, tohum 42/1/2)

Çıktılar `outputs/dnn_edgeiiot/two_signal/two_signal_C_seq_ack_yok_time.json`, `s1/…_time_seed1.json`, `s2/…_time_seed2.json`,
kayıt `logs/log_two_signal_C_time.txt`. Rastgele bölme sütunu aynı tohumların ana koşusu (tablolar yukarıda).

| 5 aile ortalaması, 3 tohum | Rastgele bölme | Zaman bölmesi |
|---|---|---|
| Bilinen sınıflarda macro-F1 | 0,875 | 0,757 ± 0,003 |
| Alarm AUROC | 0,862 ± 0,001 | 0,795 ± 0,010 |
| Kontrolsüz sessiz kaçış | %2,52 ± 0,25 | **%4,82 ± 0,16** |
| Enerji kontrolü, q = %1: sessiz kaçış / kontrolün analist yükü | %1,95 / %0,8 | **%0,05** / %4,0 |
| q = %5 | %0,53 / %3,3 | **%0,05** / %4,4 ± 1,0 |
| q = %10 | %0,08 / %6,2 | %0,05 / %11,0 |

Aile başına (zaman, 3 tohum ort.): kontrolsüz kaçış BRUTEFORCE **%22,7** (rastgele %10,7), WEB %1,4, DDOS/RECON/MALWARE ≈ %0; q = %5'te
kaçış BRUTEFORCE %0, WEB %0,25; kontrolün analist yükü BRUTEFORCE %12,8, WEB %3,1, diğerleri %1,9–2,4. q = %0,5 ile %5 arasında
sonuçlar çoğu tohum ve ailede birebir aynı (tohum 1 ve 2'de yük q = %0,5'te de %4,6 ve %3,3).

**Önceden yazılan çerçeveye göre değerlendirme:**
1. **Ölçüte göre "dayanıklı":** q = %5'te enerji kontrolü sessiz kaçışı %4,82'den %0,05'e indiriyor (yaklaşık %99 azalma; ölçüt en az
   yarı); kontrolün analist yükü %4,4 (ölçütteki sınır %3,3'ün iki katı, %6,6). Üç tohumda da aynı yön.
2. **Ama analist bütçesi zamanda tutmuyor (önemli yan bulgu):** eşik kalibrasyondan seçildiği hâlde gerçekleşen yük bütçeye uymuyor:
   q = %0,5 ve %1'de bile normal trafiğin %3,3–4,6'sı analiste gidiyor (rastgele bölmede %0,4–0,8). Yani "gelecekteki" normal trafiğin
   bir kısmı kalibrasyondaki normal trafikten belirgin daha yüksek enerjili; eşik, aralarındaki boşluğa düştüğü için q'ya tepki
   vermiyor (plato). Kural kaçışı yine durduruyor, ama bunu bütçeden fazla analist yüküyle yapıyor. Sahada eşiğin düzenli aralıklarla
   güncel normal trafikle yeniden kalibre edilmesi gerekir; tezde öneri ve sınırlılık olarak yazılır.
3. **Model bütün olarak zaman kaymasında zayıflıyor:** bilinen macro-F1 0,875 → 0,757, alarm AUROC 0,862 → 0,795, kontrolsüz kaçış iki
   katına çıkıyor (artışın tamamı BRUTEFORCE'tan). İki sinyal kuralının ikinci kontrolü bu kaybı telafi ediyor; kontrolün değeri zaman
   bölmesinde rastgele bölmeden daha büyük.
4. Diğer kontroller (q = %5, tohum ort.): MSP kaçış %0,05 / yük %5,8; anlaşmazlık %0,01 / %7,8; kNN %0,74 / %12,7. Enerji en düşük yükle
   aynı düzeyde kaçış veriyor; kNN yine en kötüsü.

## Zaman bölmesinde yeniden kalibrasyon. Analiz planı (sonuçlardan ÖNCE yazıldı, 31.10.2026)

Soru: Zaman bölmesinde iki sinyal kuralı kaçışı durdurdu ama analist bütçesi tutmadı: q = %1'de bile normal trafiğin %4,0'ı kontrole
gitti (plato; yukarıdaki sonuçlar, madde 2). Önerilen çare yeniden kalibrasyon: model aynı kalır, yalnız eşikler daha yeni trafikle
yeniden seçilir. Bu çare bütçeyi geri getiriyor mu, kaçışı bozmadan?

- **Kod:** `src/two_signal.py --split time --skip-cp --recal-frac 0.25` (ortak araç; `recalibration()`). Bölme, model, LOFO ve q
  değerleri zaman bölmesi deneyiyle aynı. Test penceresi her ince etikette kayıt sırasıyla ikiye ayrılır: **ilk %25 W1** (yeniden
  kalibrasyon penceresi; etiketin verisinin %5'i), **kalan %75 W2** (değerlendirme). Bütün sayılar **yalnız W2'de** ölçülür; üç
  eşik seçimi aynı satırlarda karşılaştırılır:
  - **base:** eşikler eskisi gibi eğitim havuzunun son %10'undan (yeniden kalibrasyon yok);
  - **R1 (yalnız kontrol eşiği):** alarm eşiği aynı; kontrol eşiği W1'deki gerçek BENIGN, alarm almamış ve BENIGN denmiş satırların
    (1 − q) yüzdeliği. Sahada yalnız "onaylanmış normal trafik" gerektirir;
  - **R2 (iki eşik):** alarm eşiği W1'in bilinen satırlarının %95'i, kontrol eşiği R1 gibi (yeni alarm eşiğiyle). Bilinen
    saldırıların da etiketli olmasını gerektirir.
  Görülmemiş ailenin satırları W1'de hiçbir eşikte kullanılmaz.
- **Koşul C, 5 aile, model tohumu 42 / 1 / 2.** Çıktı `outputs/dnn_edgeiiot/two_signal/two_signal_C_seq_ack_yok_time_recal*.json`
  (anahtar `recalibration`).
- **Raporlanan** (W2, 5 aile ortalaması ± tohum sapması ve aile başına; enerji kontrolü ana, diğerleri ek): q = %0,5 / 1 / 2 / 5 /
  10'da kontrolün analist yükü (normal trafiğin kontrole giden payı), alarmın normal trafikteki yükü, toplam yük ve sessiz kaçış.
- **Yorum çerçevesi (önceden):** R1 için "bütçe geri geldi" yazılır, eğer (a) q = %1 ve %5'te kontrolün yükü q'nun en fazla 2 katı
  ise (≤ %2 ve ≤ %10) ve (b) yük q ile birlikte artıyorsa (plato yok: q = %1'deki yük q = %5'tekinden küçük) ve (c) q = %5'te sessiz
  kaçış base'den en fazla 0,5 puan yüksekse. (a) veya (b) tutmazsa "yeniden kalibrasyon yetmiyor" yazılır ve aile bazında nedeni
  raporlanır; (c) tutmazsa "bütçe kaçış pahasına geri geliyor" yazılır. R2 aynı ölçütlerle ayrıca raporlanır. Hangisi çıkarsa çıksın
  raporlanır.
- **Bilinen sınırlılıklar:** W1 ve W2 aynı kayıt içinde ardışık parçalar; gerçek zaman ekseni yok (zaman bölmesiyle aynı sınırlılık).
  W1'in etiketli olduğu varsayılır (sahada analistin onayladığı trafik). Tek bir pencere oranı (%25) önceden seçildi; başka oranlar
  denenirse duyarlılık olarak ayrıca yazılır.

### Zaman bölmesinde yeniden kalibrasyon: sonuçlar (02.11.2026; koşul C, 5 aile, tohum 42/1/2)

Kaynak: Kaggle kaydı (her tohumun sonundaki W2 tablosu; enerji kontrolü, 5 aile ortalaması). JSON'lar
(`two_signal_C_seq_ack_yok_time_recal*.json`) depoya gönderilmedi ve aranmayacak (09.12.2026 kararı): sayılar kayıttan elle
aktarıldı, aile başına ayrıntı yok. Tezde sınırlılık olarak yazılır.

| W2, 3 tohum ort. (tohumlar 42 / 1 / 2) | q = %0,5 | q = %1 | q = %5 | q = %10 |
|---|---|---|---|---|
| Kontrolün yükü, base | %5,3 | %5,3 (5,4 / 6,2 / 4,4) | %5,9 (7,1 / 6,2 / 4,4) | %13,4 |
| Kontrolün yükü, R1 (yalnız kontrol eşiği W1'den) | %5,9 | %5,9 (7,1 / 6,2 / 4,4) | %5,9 | %13,5 |
| Kontrolün yükü, R2 (iki eşik W1'den) | %5,4 | %5,4 (7,0 / 4,8 / 4,3) | %5,4 | %13,0 |
| Sessiz kaçış (üç seçenekte aynı) | %0,02 | %0,02 | %0,02 | %0,02 |
| Toplam yük (alarm + kontrol), base / R1 / R2 | – | %13,2 / %13,8 / %13,8 | %13,8 / %13,8 / %13,8 | %21,2 / %21,4 / %21,6 |

**Önceden yazılan çerçeveye göre değerlendirme: "yeniden kalibrasyon yetmiyor".**
(a) tutmuyor: q = %1'de kontrolün yükü R1'de %5,9 (sınır %2). (b) tutmuyor: plato sürüyor, yük q = %0,5'ten %5'e kadar
değişmiyor (R1'de üç tohumda da birebir aynı). (c) tutuyor: kaçış değişmiyor. R2 de aynı. Ayrıca alarmın kendisi W2'de normal
trafiğin ≈ %8'ini analiste gönderiyor (toplam yük − kontrol yükü); eşiği W1'den yeniden seçmek (R2) bunu da düşürmüyor.

**Yorum (sonuçtan sonra, hipotez):** yakın geçmişten (W1) seçilen eşik W2'deki fazlalığı hiç görmüyor; yani W2'deki işaretlenen
normal trafik W1'de ve kalibrasyonda bulunmayan türden. Normal etiketi birçok cihazın kaydı art arda eklenerek oluşmuşsa "kayıt
sırası" kısmen cihaz sırasıdır ve son pencere eğitimde görülmemiş cihazları içerir (demodaki Modbus bulgusunun aynısı). Bu durumda
sorun eşik kayması değil yeni cihazdır ve çare eşik değil, yeni cihazın normal trafiğinin eğitime eklenmesidir. Sınama:
`src/time_window_check.py` (pencerelerde yeni vektör payı ve cihaz parmak izi `mqtt.topic_len`).

**Sınama sonucu (`src/time_window_check.py`, Kaggle CPU, 02.11.2026; JSON henüz depoda değil):** zararsız satırlar fit 28.800,
cal 3.200, W1 2.000, W2 6.000. Önceki pencerelerde hiç görülmemiş vektör payı: cal %2,4, W1 %1,5, **W2 %21,1** (W1 eklense de
değişmiyor). Hipotez desteklendi: W2'deki normal trafiğin beşte biri önceki dönemlerde hiç bulunmayan türden. İçeriği
(`tcp.dstport`, `tcp.len` dağılımları): W2'de daha önce olmayan değerler var: `tcp.dstport` 62302 (%9,4; yeni bir oturumun
istemci geçici portu), 0 (%3,9; TCP dışı paket), 502 (%0,4; Modbus) ve `tcp.len` 27 (%8,2, cal'de %1,7; demodaki Modbus
cevaplarının uzunluğu). `mqtt.topic_len` bu örneklemde hep 0 (cihaz parmak izi olarak kullanılamadı). İki kaynak: (1) kaydın
sonunda beliren Modbus trafiği, (2) geçici port numarasının oturum kimliği gibi davranması (yeni oturum = görülmemiş vektör).
İkisi de eşik ayarıyla düzelmez. Sınırlılık: yeni vektörlerin işaretlenen satırlarla birebir aynı olduğu henüz ölçülmedi (satır
dosyaları ile yapılabilir). Olası devam: zaman bölmesini portsuz koşulda (E) tekrarlamak; port kaynaklı kısmı ayırır.

## Zaman bölmesi, portsuz koşul (E) (#9). Analiz planı (sonuçlardan ÖNCE yazıldı, 26.11.2026)

Soru: Zaman bölmesinde analist yükü bütçeye uymadı (q = %1'de bile ~%4; plato) ve yeniden kalibrasyon düzeltmedi. Sınama, W2'deki
normal trafiğin %21,1'inin daha önce hiç görülmemiş vektör olduğunu, kaynaklardan birinin de geçici portların oturum kimliği gibi
davranması olduğunu gösterdi; #24 de analist yükünün neredeyse tamamının eğitimde benzeri olmayan normal satırlardan geldiğini
buldu. Portlar (ve sayaçlar) çıkarılınca bu "yenilik" ve plato kayboluyor mu? Kaybolursa sorun port vekilidir ve portsuz model
canlıya daha uygundur; kaybolmazsa sorun gerçekten yeni cihazdır.

- **Kod:** (1) `src/time_window_check.py --condition E_hepsi_cikarildi` (model yok, CPU; pencereler C ile aynı). (2)
  `src/two_signal.py --split time --skip-cp --condition E_hepsi_cikarildi`, model tohumu 42 / 1 / 2 (Kaggle GPU). Bölme, LOFO,
  eşik tanımları, q değerleri ve TabM ayarları C'nin zaman bölmesi koşusuyla aynı; yalnız koşul farklı (portlar, tcp.seq/ack ve
  iki sayaç çıkarılmış). Satır dosyaları depoya alınır (alarmın normal trafikteki yükü için).
- **Karşılaştırma:** C, zaman bölmesi (29.10, 3 tohum; yukarıda) ile yan yana; ayrıca E, rastgele bölme (tohum 42; "Portsuz bekçi").
- **Raporlananlar** (5 aile ortalaması ± tohum sapması ve aile başına): bilinen macro-F1, alarm AUROC, kontrolsüz kaçış; enerji
  kontrolüyle q = %0,5 / 1 / 2 / 5 / 10'da sessiz kaçış ve kontrolün yükü; alarmın normal trafikteki yükü ve toplam yük (satır
  dosyalarından); W2'de daha önce görülmemiş normal vektör payı.
- **Yorum çerçevesi (önceden):**
  - **Ölçüt 1, yenilik:** E'de W2'nin yeni vektör payı C'dekinin (%21,1) en fazla yarısıysa (≤ %10,6) "yeniliğin önemli kısmı port
    kaynaklı" yazılır; değilse "yenilik port dışında (cihaz)".
  - **Ölçüt 2, analist yükü** (enerji kontrolü, 3 tohum ortalaması): (a) q = %5'te kontrolün yükü C'nin zaman bölmesindekinin
    (%4,4) en fazla yarısı (≤ %2,2), (b) plato yok (q = %1'deki yük q = %5'tekinden küçük), (c) q = %5'te sessiz kaçış C'nin zaman
    bölmesindekinden (%0,05) en fazla 0,5 puan yüksek. Üçü de tutarsa "plato port kaynaklı; portsuz model canlıya daha uygun".
    (a) tutup (c) tutmazsa "yük düşüyor ama kaçış pahasına". (a) tutmazsa "plato port kaynaklı değil". (b) ayrıca raporlanır.
  - **Önceden bilinen risk:** rastgele bölmede koşul E'de enerji skorlarında büyük bağlar vardı ve kontrol q ≤ %5'te hiç çalışmadı
    (yük %0, kaçış azalmadı). Aynısı burada olursa (a) tutar ama (c) büyük ihtimalle tutmaz; sonuç "kör bekçi" olarak yazılır, yükün
    düşmesi başarı sayılmaz.
- **Bilinen sınırlılıklar:** zaman bölmesinin sınırlılıkları (kayıt sırası gerçek zaman ekseni değil). E, portların yanında
  sayaçları da çıkarır; etki "port + sayaç" olarak okunur (yalnız port için B koşulu gerekir, burada koşulmaz).

### Zaman bölmesi, portsuz koşul (E): sonuçlar (26.11.2026; Kaggle GPU, 5 aile, tohum 42/1/2)

Çıktılar `outputs/dnn_edgeiiot/two_signal/time_window_check_E_hepsi_cikarildi.json`, `two_signal_E_hepsi_cikarildi_time.json`,
`s1/…_time_seed1.json`, `s2/…_time_seed2.json` ve satır dosyaları. C sütunu 29.10 zaman bölmesi koşusu (aynı tohumlar). Toplam yük
(alarm VEYA kontrol) E'de satır dosyalarından (kontrol kararları #26'daki gibi yeniden üretildi); C'nin zaman bölmesi satır dosyaları
depoda olmadığından C için yalnız kontrol yükü var.

| 5 aile ortalaması (tohum 42 / 1 / 2) | C, zaman bölmesi | E, zaman bölmesi |
|---|---|---|
| W2'de daha önce görülmemiş normal vektör payı | %21,1 | **%5,5** |
| Bilinen macro-F1 | 0,757 / 0,754 / 0,760 | 0,640 / 0,636 / 0,636 |
| Alarm AUROC | 0,806 / 0,792 / 0,787 | 0,756 / 0,757 / 0,802 |
| Kontrolsüz sessiz kaçış | %4,8 / 5,0 / 4,7 | %2,8 / 2,8 / 2,7 |
| Kontrolün yükü, q = %1 | %4,1 / 4,6 / 3,3 | %1,0 / 0,9 / 0,9 |
| Kontrolün yükü, q = %5 | %5,3 / 4,6 / 3,3 (ort. %4,4) | **%2,0 / 1,7 / 0,9 (ort. %1,5)** |
| Kontrolün yükü, q = %10 | %11,4 / 11,5 / 10,2 | %2,0 / 1,7 / 0,9 |
| Sessiz kaçış, q = %5 | %0,01 / 0,10 / 0,04 | %0,05 / 0,10 / 0,05 |
| Alarmın normal trafikteki yükü | – | %10,6 / 10,8 / 9,7 |
| Toplam yük, q = %5 | – (W2'de ≈ %13,8, yeniden kalibrasyon koşusu) | %12,6 / 12,5 / 10,6 |

Aile başına (E, 3 tohum ort., q = %5): kontrolsüz kaçış WEB **%11,8**, DDOS %1,7, diğerleri ≤ %0,3; enerjiyle kaçış en çok %0,2
(DDOS); kontrolün yükü %1,2–2,0.

**Önceden yazılan ölçütlere göre değerlendirme:**
1. **Yenilik:** W2'nin yeni vektör payı %21,1 → %5,5 (sınır ≤ %10,6) → **sağlandı**: yeniliğin yaklaşık dörtte üçü port (ve
   sayaç) kaynaklı. Kalan pay gerçek yeni trafik: W2'de `tcp.len` 27'nin payı %8,2 (cal'de %1,7; demodaki Modbus cevabı).
2. **Analist yükü:** (a) q = %5'te kontrolün yükü ort. %1,5 (sınır ≤ %2,2) → tutuyor; (b) plato yok: yük q ile artıyor (q = %1'de
   %0,9–1,0, q = %5'te %0,9–2,0; tohum 2'de artış küçük) → tutuyor; (c) q = %5'te kaçış %0,05–0,10 (sınır ≤ %0,55) → tutuyor.
   Plandaki ifadeyle: **"plato port kaynaklı"**. Rastgele bölmede korkulan "kör bekçi" burada yok: kontrol hem çalışıyor hem
   kaçışı durduruyor.

**Betimleyici ve ölçütün kapsamadığı (önemli):**
- **Toplam analist yükü düşmüyor:** E'de alarmın kendisi (üye anlaşmazlığı) normal trafiğin %10'unu analiste gönderiyor; toplam
  %10,6–12,6, C'nin W2'deki ≈ %13,8'inden yalnız biraz az. Plan ölçütü kontrol yükü üzerineydi; "portsuz model canlıya daha
  uygun" sonucu bu yüzden yalnız kontrol (bekçi) için geçerli, sistemin toplam yükü için değil.
- **Sınıflandırma belirgin zayıflıyor:** bilinen macro-F1 0,757 → 0,637. Portlar sınıflandırma için hâlâ bilgi taşıyor.
- **Kaçışın hangi aileden geldiği değişiyor:** WEB'in kontrolsüz kaçışı E'de %11,8 (C'de zaman bölmesinde %1,4); rastgele
  bölmedeki E bulgusuyla aynı yön.
- **Karar (26.11.2026, Gamze):** demo paketi ve tezin ana sonuçları koşul C'de kalır (bütün ana sayılar C ile ölçüldü; E'nin
  sınıflandırma ve WEB kaçışı zayıflıkları). Bu deney tezde bulgu ve gelecek çalışma önerisi olarak yazılır: zaman kaymasındaki
  bekçi yükünün büyük kısmı port vekilinden geliyor; canlıda port alanlarının kimlik gibi davranmaması (ör. geçici portun
  gruplanması) ya da yeni trafik payının izlenmesi önerilir; bunun sınıflandırmaya ve kaçışa etkisi ayrıca sınanmalı.

## Literatür karşılaştırması: OpenMax, Mahalanobis, otokodlayıcı. Analiz planı (sonuçlardan ÖNCE yazıldı, 29.10.2026)

Soru: Açık küme tanıma ve dağılım dışı tespit literatüründe bilinen yöntemler, TabM'in üye anlaşmazlığından (tezin alarmı) ve enerjisinden (tezin BENIGN kontrolü) daha iyi mi? Eşik yok; aşağıdakilerin tamamı raporlanır. Bir yöntem TabM skorlarını geçerse bu açıkça yazılır.

- **Kod:** `src/open_set_baselines.py` (ortak araç, `--dataset`). Koşul C, 5 aile, LOFO bölmesi önceki deneylerle aynı; model tohumları 42, 1, 2.
- **Yöntemler** (ayarlar sabit, sonuçlara bakılarak seçilmedi):
  - **OpenMax** (Bendale ve Boult, CVPR 2016): aktivasyon vektörü = TabM üyelerinin ortalama logiti; sınıf merkezi = eğitimde doğru sınıflanan satırların ortalaması; uzaklık eucos; her sınıfta en büyük 20 uzaklığa Weibull; alfa = bilinen sınıf sayısı. Skor = "bilinmeyen" olasılığı.
  - **Mahalanobis** (Lee vd., NeurIPS 2018): TabM omurgasının son gizli çıktısı (üye ortalaması, 512 boyut); sınıf koşullu Gauss, ortak kovaryans (Ledoit-Wolf); en yakın sınıf merkezine uzaklık. Girdi pertürbasyonu ve katman topluluğu kullanılmaz (sadeleştirilmiş, yaygın varyant).
  - **Otokodlayıcı:** bilinen eğitim trafiğiyle eğitilen MLP (64-16-64, ReLU, Adam, %10 doğrulamayla erken durdurma, en fazla 50 epoch, en fazla 100 bin satır); girdi TabM'in ön işlenmiş özellikleri; skor = yeniden üretim hatası. IDS literatüründe yaygın anomali tespiti tabanı.
  - **Referanslar** (aynı TabM'den): üye anlaşmazlığı, enerji, MSP; ve kNN.
- **Ölçümler:**
  1. Tek başına bilinmeyen skoru olarak: AUROC; kalibrasyon eşiğinde (%95 bilinen kabul) yakalanan bilinmeyen, yanlış reddedilen bilinen, BENIGN'e sessiz kaçış.
  2. İki sinyal kuralında BENIGN kontrolü olarak (alarm = TabM anlaşmazlığı, değişmez): q = %1 / 5 / 10'da sessiz kaçış ve normal trafiğin analiste gitme oranı.
  3. 5 aile ortalaması, tohumlar arası ortalama ± standart sapma, aile başına; tohum başına TabM referansına göre fark (AUROC'ta anlaşmazlığa, q = %5 sessiz kaçışta enerjiye). Üç tohumla anlamlılık testi yapılmaz; farkın tohumlar arası yönü raporlanır.
- **Yorum çerçevesi (önceden):** Bu yöntemlerden biri AUROC'ta TabM anlaşmazlığını geçerse "alarm için daha iyi bir skor var" diye raporlanır; BENIGN kontrolünde enerjiyi aynı analist yükünde geçerse kontrol skoru olarak önerilir. Tezin katkısı (iki sinyal kuralı, analist bütçesi, açıklanabilirlik) skordan bağımsızdır; sonuç hangi yöne çıkarsa çıksın kural değişmeden kalır, yalnız hangi skorla çalıştırılacağı güncellenir.
- **Bilinen sınırlılık:** kNN koşul C'de AUROC'ta TabM anlaşmazlığını zaten geçiyor (0,88'e karşı 0,86), ama BENIGN kontrolünde işe yaramıyor; yeni yöntemler de bu iki ölçütle ayrı ayrı değerlendirilecek.

- **Sapma notu (29.10.2026, sonuçlardan önce, hızlı denemede):** Mahalanobis skorunda hassasiyet matrisinin Cholesky ayrışımı
  gerçek TabM omurga çıktısında çöktü ("positive definite değil"; ölü ReLU birimleri kovaryansı neredeyse tekil yapıyor). Hesap
  float64'e ve kovaryansın özdeğer ayrışımına geçirildi (en büyük özdeğerin 1e-9'u taban). Yöntem aynı: kovaryansın tersi
  tanımlıysa uzaklık değişmez (sentetik veride eski hesapla birebir aynı sonucu verdiği doğrulandı); yalnız sayısal olarak
  tekil yönlere sonsuz ağırlık verilmez.

### Literatür karşılaştırması: sonuçlar (29.10.2026; koşul C, 5 aile, tohum 42/1/2; çıktı `outputs/dnn_edgeiiot/open_set_baselines/`)

**1. Tek başına bilinmeyen skoru** (5 aile ortalaması, tohumlar arası ort. ± sd; eşik: bilinenlerin %95'i kabul):

| Skor | AUROC | Yakalanan bilinmeyen | BENIGN'e sessiz |
|---|---|---|---|
| TabM anlaşmazlığı (tez) | 0,862 ± 0,001 | %48,9 | %2,52 |
| Mahalanobis | 0,861 ± 0,004 | %54,9 | %2,79 |
| kNN | 0,881 | %54,1 | %2,76 |
| Otokodlayıcı | 0,695 ± 0,020 | %45,2 | %4,21 |
| TabM MSP | 0,752 | %9,8 | %6,00 |
| TabM enerji | 0,744 ± 0,006 | %12,2 | %5,94 |
| OpenMax | 0,720 ± 0,002 | %11,1 | %6,22 |

Mahalanobis AUROC'ta anlaşmazlıkla eşit (tohum başına fark −0,004 / +0,004 / −0,002), kNN önceden bilindiği gibi biraz önde
(+0,019). Otokodlayıcı ve OpenMax geride. Önceden yazılan kurala göre: "alarm için anlaşmazlıktan açıkça daha iyi bir skor"
yok; özellik uzayı uzaklıkları (kNN, Mahalanobis) aynı düzeyde.

**2. İki sinyal kuralında BENIGN kontrolü olarak** (alarm = TabM anlaşmazlığı, sabit; kontrolsüz sessiz kaçış ort. %2,52):

| Kontrol | q = %1 kaçış / inceleme | q = %5 kaçış / inceleme | q = %10 kaçış / inceleme |
|---|---|---|---|
| **TabM enerji (tez)** | %1,95 / %0,8 | **%0,53 / %3,3** | %0,08 / %6,2 |
| TabM MSP | %1,98 / %0,8 | %0,68 / %3,2 | %0,05 / %6,6 |
| OpenMax | %1,99 / %0,8 | %0,73 / %3,2 | %0,09 / %6,8 |
| TabM anlaşmazlığı | %2,06 / %0,8 | %0,89 / %3,6 | %0,10 / %7,3 |
| kNN | %2,48 / %1,0 | %2,31 / %3,9 | %1,73 / %8,0 |
| Mahalanobis | %2,47 / %0,9 | %2,33 / %4,2 | %2,07 / %8,1 |
| Otokodlayıcı | %2,48 / %0,9 | %2,48 / %4,3 | %2,42 / %8,2 |

Kaçışların asıl olduğu ailede (BRUTEFORCE, kontrolsüz %10,67) q = %5'te: enerji %2,33, MSP %3,02, OpenMax %3,27; kNN %10,14,
Mahalanobis %10,45, otokodlayıcı %10,59 (yani neredeyse hiç durdurmuyorlar). WEB'de (kontrolsüz %1,75): enerji %0,23;
Mahalanobis %1,17, otokodlayıcı %1,73.

**Yorum (önceden yazılan çerçeveye göre):**
- BENIGN kontrolünde enerji tüm tohumlarda en iyi (q = %5'te Mahalanobis'e göre +%1,6–2,0, otokodlayıcıya göre +%1,7–2,1 puan
  daha az kaçış; inceleme yükü de daha düşük). Önceden yazılan kurala göre "kontrol olarak başka bir yöntem daha iyi" sonucu çıkmadı.
- Ayrışma sistematik: çıkış katmanından gelen skorlar (enerji, MSP, OpenMax) kontrol olarak çalışıyor; özellik/girdi uzayı
  yoğunluğuna bakanlar (kNN, Mahalanobis, otokodlayıcı) AUROC'ta iyi olsa bile kaçışları durduramıyor. Bu, ikiz kontrolüyle
  tutarlı: sessiz kaçışların en yakın eğitim komşusu %76–96 BENIGN, yani girdi uzayında normal trafiğin içindeler; uzaklık
  temelli yöntemler onları "normal" görüyor.
- Dolayısıyla "tek başına iyi ayırmak" ile "BENIGN'e kaçışı durdurmak" farklı ölçülerdir; tezin iki sinyalli tasarımı (alarm için
  anlaşmazlık, kontrol için enerji) bu iki rol ayrı tutulduğu için savunulabilir. Ek bir ağ (otokodlayıcı) eğitmek iki rolde de
  kazanç getirmedi.
- Sınırlılık: Mahalanobis/kNN AUROC'ta anlaşmazlığa eşit ya da biraz önde olduğundan, alarm sinyali olarak anlaşmazlığın
  üstünlüğü iddia edilmez; iddia, ek model ve ek veri yapısı gerektirmeden aynı düzeyde olmasıdır.

## Baz modeller: çoğunluk sınıfı, "her şeye normal" ve rastgele inceleme. Analiz planı (sonuçlardan ÖNCE yazıldı, 26.11.2026)

Soru: Tezin sayıları (bilinen sınıflarda macro-F1, sessiz kaçış, analist yükü) hiçbir şey öğrenmeyen kurallara göre ne kadar iyi?
"%0,5 sessiz kaçış" tek başına iyi mi kötü mü söylemez; aynı test satırlarında bir alt sınırla yan yana konunca anlam kazanır.

- **Kod:** `src/trivial_baselines.py` (model eğitimi yok, veri seti gerekmez, CPU). Girdi: `two_signal.py`'nin kaydettiği test
  satırı dosyaları `outputs/dnn_edgeiiot/two_signal/{.,s1,s2}/rows_<AİLE>_C_seq_ack_yok.npz` (kategori, TabM tahmini, alarm) ve
  aynı klasörlerdeki `two_signal_C_seq_ack_yok.json` (enerji kontrolünün sonuçları). Koşul C, 5 aile, tohum 42/1/2; test
  satırları tezin sayılarıyla birebir aynı.
- **Baz kurallar** (ayarlar sabit):
  1. **Çoğunluk sınıfı:** her aile için o katlamanın en sık bilinen kategorisini her bilinen test satırına söyler. Ölçüm: bilinen
     test satırlarında macro-F1 (`two_signal.py` ile aynı tanım: `labels=` bilinen kategoriler). Eğitim dağılımı satır
     dosyalarında yok; bölme etiket bazında katmanlı (%80/20) olduğundan eğitimdeki en sık kategori testtekiyle aynıdır, bu
     yüzden test satırlarından alınır (sabit tahmincide yalnız hangi sınıfın seçildiğini belirler).
  2. **"Her şeye normal" (hiç alarm yok, kontrol yok):** her satıra BENIGN der. Sessiz kaçış = görülmemiş ailenin bütün satırları
     (%100), analist yükü %0. Tanım gereği; ölçeğin uç noktası olarak tabloya yazılır.
  3. **Rastgele inceleme:** alarm TabM anlaşmazlığıyla aynı kalır; BENIGN kontrolü yerine BENIGN denen ve alarm almayan
     trafiğin rastgele r kadarı analiste gider. Beklenen sessiz kaçış = kontrolsüz kaçış × (1 − r). r, rastgele incelemenin
     normal (BENIGN) test trafiğindeki yükü enerji kontrolünün aynı aile, tohum ve q'daki GERÇEKLEŞEN yüküne (JSON'daki
     `benign_review`) eşit olacak şekilde seçilir: r = gerçekleşen yük ÷ normal trafiğin alarm almayıp BENIGN denen payı (satır
     dosyasından). Yani iki kural aynı analist yükünde karşılaştırılır. Beklenen değer kapalı formülle hesaplanır; ayrıca
     1.000 rastgele çekilişle %95 aralığı verilir (tohum 0).
- **Raporlanacaklar:** aile başına ve 5 aile ortalaması; TabM'in bilinen macro-F1'i ve enerji kontrolünün sessiz kaçışı (q = %1 / 2 /
  5 / 10) aynı tabloda, tohumlar arası ort. ± sd. Her ailede bilinen test satır sayısı ve çoğunluk kategorisi.
- **Yorum çerçevesi (önceden):**
  - macro-F1: TabM, çoğunluk sınıfının açıkça üstünde olmalı (beklenen çoğunluk macro-F1'i ≈ 1/(bilinen kategori sayısı) × o
    sınıfın F1'i, yani 0,1 civarı). Değilse sınıflandırma iddiası geçersiz sayılır.
  - **Ana ölçüt, BENIGN kontrolü:** enerji kontrolü q = %5'te, aynı gerçekleşen yükteki rastgele incelemeye göre sessiz kaçışı
    (5 aile ortalaması) **en az 2 kat** düşürmeli, 3 tohumun HER BİRİNDE. Sağlanırsa "kontrol skoru, bütçeyi rastgele harcamaktan iyi" denir.
    1–2 kat arasıysa "kısmen; kazancın bir kısmı yalnızca bütçeden geliyor" diye raporlanır. Kazanç 1 katın altındaysa
    (rastgele kadar ya da kötü) kontrolün katkısı yok demektir; bu olumsuz bulgu da tezde aynen yazılır.
  - q = %1, 2, 10 ve aile başına sonuçlar betimleyicidir; ölçüte girmez. Kaçışın sıfır olduğu ailelerde (DDOS, RECON, MALWARE)
    oran tanımsızdır; yalnız ortalama ve kaçışın görüldüğü aileler (WEB, BRUTEFORCE) yorumlanır.
- **Bilinen sınırlılık:** çoğunluk kategorisi test satırlarından okunur (yukarıda). Zaman bölmesi bu planın dışında (gerekirse ayrı
  plan).

### Baz modeller: sonuçlar (26.11.2026; koşul C, 5 aile, tohum 42/1/2; çıktı `outputs/dnn_edgeiiot/trivial_baselines/`)

Kod: `python src/trivial_baselines.py` (CPU, birkaç saniye). Doğrulama: satır dosyalarından hesaplanan kontrolsüz sessiz kaçış, 15
aile × tohum çiftinin hepsinde sonuç JSON'undakiyle birebir aynı (aynı test satırları).

**1. Bilinen sınıflarda macro-F1** (5 aile ortalaması): çoğunluk sınıfı **0,111** (3 tohumda aynı; tahminci modelden
bağımsız), TabM **0,875 ± 0,000** (0,8751 / 0,8747 / 0,8745). Çoğunluk kategorisi DDOS ailesi dışarıdayken RECON, diğer dört
ailede DDOS (etiket başına 40 bin sınırı ve DDOS'un 4 etiketi yüzünden). Aile başına çoğunluk 0,089–0,123, TabM 0,82–0,94.
Ölçüte göre: TabM çoğunluk sınıfının açıkça üstünde; sınıflandırma iddiası geçerli.

**2. Sessiz kaçış, aynı analist yükünde** (5 aile ortalaması, tohumlar arası ort. ± sd; "her şeye normal" kuralında %100 kaçış, %0 yük):

| q | Normal trafikte gerçekleşen yük | Enerji kontrolü | Rastgele inceleme | Oran (rastgele / enerji), tohum 42 / 1 / 2 |
|---|---|---|---|---|
| %1 | %0,82 ± 0,05 | %1,95 ± 0,26 | %2,49 ± 0,25 | 1,24 / 1,35 / 1,25 |
| %2 | %1,54 ± 0,07 | %1,60 ± 0,12 | %2,47 ± 0,24 | 1,61 / 1,56 / 1,47 |
| **%5** | %3,34 ± 0,25 | **%0,53 ± 0,25** | %2,39 ± 0,24 | **3,57 / 8,73 / 3,87** |
| %10 | %6,25 ± 0,49 | %0,08 ± 0,01 | %2,28 ± 0,23 | 28,9 / 24,9 / 30,4 |

Kontrolsüz (yalnız alarm) kaçış %2,52. Rastgele incelemenin 1.000 çekilişlik %95 aralıkları dar (q = %5'te WEB'de ±0,1 puan,
BRUTEFORCE'ta ±0,2 puan); enerji kontrolünün değerleri her tohumda bu aralıkların çok altında (ör. BRUTEFORCE, q = %5: enerji
%3,4 / %0,9 / %2,7, rastgele %11,0 / %9,7 / %9,6).

**Önceden yazılan ölçüte göre değerlendirme:** q = %5'te oran her tohumda ≥ 2 (3,6 / 8,7 / 3,9) → **sağlandı**. Enerji
kontrolü, analist bütçesini rastgele harcamaktan 3,6–8,7 kat daha az sessiz kaçış veriyor; kazanç yalnızca "daha çok vakaya
bakmaktan" gelmiyor.

**Betimleyici (ölçüte girmez):** küçük bütçelerde (q ≤ %2) kazanç yalnızca 1,2–1,6 kat; enerji kontrolünün asıl ayırt edici
gücü %3 civarındaki yükten sonra ortaya çıkıyor. Bu, 21.10 bulgusuyla ("etkili olması için %1'den büyük bütçe gerekiyor")
tutarlı ve tezde q = %5 seçiminin gerekçesi olarak yazılabilir.

## Aile başına örnek sayıları ve bootstrap %95 güven aralıkları (#26). Analiz planı (sonuçlardan ÖNCE yazıldı, 26.11.2026)

Soru: Tezin ana sayıları (sessiz kaçış, analist yükü) test satırlarının şansına ne kadar bağlı? Şimdiye kadar yalnız tohum sapması
(modeli 3 kez eğitmenin değişkenliği) raporlandı; aynı model başka bir test örneğinde ne verirdi, bu ayrıca ölçülür.

- **Kod:** `src/bootstrap_ci.py` (model eğitimi yok, veri seti gerekmez, CPU). Girdi: #18'deki gibi `two_signal` satır dosyaları
  ve sonuç JSON'ları (koşul C, 5 aile, tohum 42/1/2).
- **Kararların yeniden üretimi:** kontrol eşikleri satır dosyalarına kaydedilmemiş. Her aile, tohum ve q için eşik, test
  satırlarında JSON'daki inceleme sayısını (normal trafik) ve sessiz kaçış sayısını (bilinmeyen) birlikte tutturacak şekilde
  seçilir. Ön kontrol (sonuçlara bakmadan, yalnız tutarlılık): 75 durumun hepsinde böyle bir eşik var. Eşik sabit tutulur
  (canlıdaki gibi); kalibrasyon kümesinin şansı bu aralığa dahil DEĞİLDİR (sınırlılık).
- **Bootstrap:** her ailede test satırları, bilinmeyen ve normal (BENIGN) gruplar AYRI ayrı yerine koyarak yeniden çekilir
  (grup büyüklükleri sabit), B = 2.000, tohum 0. Yüzdelik yöntemi (%2,5 ve %97,5). 5 aile ortalamasının aralığı için her
  aile bağımsız çekilir, her tekrarda ortalama alınır.
- **Ölçümler** (enerji kontrolü; q = %1 / 5 / 10, ana q = %5):
  1. Sessiz kaçış: kontrolsüz (yalnız alarm) ve enerji kontrolüyle; ve ikisinin farkı (eşli: aynı çekilişte).
  2. Analist yükü (normal trafik): kontrolün gönderdiği pay ve toplam yük (alarm VEYA kontrol).
  3. Aile başına test sayıları: bilinen, bilinmeyen, normal satır; kaçışın gerçekleştiği satır sayısı (aralığın neden geniş ya
     da dar olduğunu gösterir).
  4. Her ölçüm için tohum sapmasıyla yan yana: bootstrap aralığının yarı genişliği ile tohumlar arası standart sapma.
- **Yorum çerçevesi (önceden):**
  - **Ana ölçüt:** "iki sinyal kaçışı azaltır" iddiası (%2,5 → %0,5) test örneğine dayanıklı sayılır, eğer q = %5'te
    5 aile ortalamasında (kontrolsüz − enerji) farkının %95 aralığının alt ucu 0'ın üstündeyse, 3 tohumun HER BİRİNDE.
    Bir tohumda aralık 0'ı içerirse "o tohumda test örneği şansından ayırt edilemiyor" diye raporlanır.
  - Betimleyici: hangi belirsizlik kaynağı büyük (test örneği mi, model tohumu mu); kaçışın görüldüğü ailelerde (WEB,
    BRUTEFORCE) aile başına aralıklar. Kaçışın ~0 olduğu ailelerde aralık dejenere olabilir; olduğu gibi yazılır.
- **Bilinen sınırlılıklar:** satırlar paket düzeyinde ve bağımsız varsayılır; aynı bağlantının paketleri birbirine bağımlı
  olduğundan gerçek belirsizlik büyük ihtimalle daha geniştir (bağlantı düzeyinde grup bootstrap'ı #19 ile birlikte, gelecek
  çalışma). Eşik ve kalibrasyon belirsizliği dahil değildir.

### Bootstrap güven aralıkları: sonuçlar (26.11.2026; koşul C, 5 aile, tohum 42/1/2; çıktı `outputs/dnn_edgeiiot/bootstrap_ci/`)

Kod: `python src/bootstrap_ci.py` (CPU, ~2 s). Kararların yeniden üretimi: 75 durumun (5 aile × 5 q × 3 tohum) hepsinde
inceleme ve sessiz kaçış sayıları JSON'la birebir tutturuldu (betik tutmazsa durur).

**1. Aile başına test sayıları** (bölme sabit, 3 tohumda aynı; "kaçan" sütunları tohum 42 / 1 / 2):

| Dışarıdaki aile | Bilinen test | Bilinmeyen test | Normal test | Kaçan, kontrolsüz | Kaçan, enerji q = %5 |
|---|---|---|---|---|---|
| DDOS | 37.927 | 21.375 | 8.000 | 10 / 10 / 59 | 2 / 5 / 54 |
| RECON | 48.398 | 10.904 | 8.000 | 5 / 5 / 5 | 1 / 1 / 1 |
| WEB | 50.727 | 8.575 | 8.000 | 198 / 119 / 133 | 28 / 28 / 2 |
| BRUTEFORCE | 55.145 | 4.157 | 8.000 | 484 / 426 / 421 | 141 / 38 / 111 |
| MALWARE | 53.011 | 6.291 | 8.000 | 0 / 0 / 0 | 0 / 0 / 0 |

Sessiz kaçışın neredeyse tamamı iki aileden geliyor: BRUTEFORCE (en az bilinmeyen satır, 4.157) ve WEB. Sayılar küçük
olduğundan bu ailelerin yüzdeleri tek tek satırlara duyarlı (ör. WEB, tohum 2: 2 satır = %0,02).

**2. 5 aile ortalaması, %95 bootstrap aralığı** (B = 2.000):

| Tohum | Kontrolsüz kaçış | Enerji kaçışı, q = %5 | Fark (kontrolsüz − enerji) | Kontrolün yükü, q = %5 |
|---|---|---|---|---|
| 42 | %2,81 [2,60; 3,01] | %0,75 [0,64; 0,86] | %2,06 [1,88; 2,24] | %3,21 [3,04; 3,38] |
| 1 | %2,35 [2,15; 2,54] | %0,26 [0,19; 0,32] | %2,09 [1,91; 2,28] | %3,63 [3,45; 3,82] |
| 2 | %2,40 [2,21; 2,60] | %0,59 [0,50; 0,69] | %1,81 [1,65; 1,98] | %3,18 [3,00; 3,35] |

**3. Aile başına %95 aralıklar** (q = %5; B = 2.000; tahmin [alt; üst], yüzde):

| Dışarıdaki aile | Tohum | Kontrolsüz kaçış | Enerji kaçışı | Fark | Kontrolün yükü (normal) | Toplam yük (alarm VEYA kontrol) |
|---|---|---|---|---|---|---|
| DDOS | 42 | %0,05 [0,02; 0,08] | %0,01 [0,00; 0,02] | %0,04 [0,01; 0,07] | %4,79 [4,31; 5,24] | %7,01 [6,45; 7,58] |
| DDOS | 1 | %0,05 [0,02; 0,08] | %0,02 [0,01; 0,05] | %0,02 [0,01; 0,05] | %2,44 [2,09; 2,76] | %5,80 [5,27; 6,34] |
| DDOS | 2 | %0,28 [0,20; 0,35] | %0,25 [0,18; 0,32] | %0,02 [0,01; 0,05] | %2,53 [2,17; 2,88] | %5,99 [5,47; 6,53] |
| RECON | 42 | %0,05 [0,01; 0,09] | %0,01 [0,00; 0,03] | %0,04 [0,01; 0,07] | %2,67 [2,33; 3,01] | %5,19 [4,74; 5,67] |
| RECON | 1 | %0,05 [0,01; 0,09] | %0,01 [0,00; 0,03] | %0,04 [0,01; 0,07] | %3,33 [2,95; 3,72] | %6,11 [5,60; 6,65] |
| RECON | 2 | %0,05 [0,01; 0,09] | %0,01 [0,00; 0,03] | %0,04 [0,01; 0,07] | %3,02 [2,65; 3,38] | %6,09 [5,53; 6,59] |
| WEB | 42 | %2,31 [1,99; 2,64] | %0,33 [0,21; 0,46] | %1,98 [1,70; 2,29] | %4,04 [3,62; 4,46] | %4,96 [4,52; 5,44] |
| WEB | 1 | %1,39 [1,14; 1,63] | %0,33 [0,20; 0,46] | %1,06 [0,85; 1,28] | %3,92 [3,51; 4,36] | %6,30 [5,79; 6,84] |
| WEB | 2 | %1,55 [1,31; 1,81] | %0,02 [0,00; 0,06] | %1,53 [1,29; 1,78] | %4,32 [3,89; 4,78] | %4,88 [4,42; 5,35] |
| BRUTEFORCE | 42 | %11,64 [10,66; 12,58] | %3,39 [2,86; 3,94] | %8,25 [7,41; 9,07] | %4,54 [4,09; 5,01] | %9,71 [9,09; 10,36] |
| BRUTEFORCE | 1 | %10,25 [9,33; 11,16] | %0,91 [0,62; 1,23] | %9,33 [8,47; 10,25] | %4,81 [4,34; 5,30] | %9,41 [8,76; 10,06] |
| BRUTEFORCE | 2 | %10,13 [9,21; 11,09] | %2,67 [2,21; 3,17] | %7,46 [6,66; 8,28] | %4,25 [3,81; 4,71] | %8,91 [8,26; 9,57] |
| MALWARE | 42 | %0,00 [0,00; 0,00] | %0,00 [0,00; 0,00] | %0,00 [0,00; 0,00] | %0,00 [0,00; 0,00] | %3,92 [3,50; 4,38] |
| MALWARE | 1 | %0,00 [0,00; 0,00] | %0,00 [0,00; 0,00] | %0,00 [0,00; 0,00] | %3,64 [3,23; 4,08] | %7,27 [6,65; 7,88] |
| MALWARE | 2 | %0,00 [0,00; 0,00] | %0,00 [0,00; 0,00] | %0,00 [0,00; 0,00] | %1,77 [1,50; 2,06] | %3,89 [3,45; 4,30] |

Okuma: kaçış ve fark yalnız WEB ve BRUTEFORCE'ta anlamlı; DDOS ve RECON'da kaçan satır 1–59 olduğundan aralıklar sıfıra
dayanıyor, MALWARE'de hiç kaçış yok. BRUTEFORCE'ta enerji kaçışının aralıkları tohumlar arasında örtüşmüyor (%2,9–3,9 / %0,6–1,2 /
%2,2–3,2): bu ailede de belirsizliğin asıl kaynağı model tohumu.

**Önceden yazılan ölçüte göre değerlendirme:** farkın %95 alt ucu her tohumda 0'ın çok üstünde (1,88 / 1,91 / 1,65 puan) →
**sağlandı**. "İki sinyal kaçışı azaltır" iddiası test örneğinin şansıyla açıklanamaz.

**Betimleyici (ölçüte girmez):**
- **Belirsizliğin asıl kaynağı model tohumu.** q = %5'te enerji kaçışının tohumlar arası sd'si 0,25 puan, bootstrap yarı
  genişliği ortalama 0,09 puan; tohum aralıkları birbiriyle örtüşmüyor (tohum 1: %0,19–0,32, tohum 42: %0,64–0,86). q = %1'de
  ikisi yakın (0,26'ya karşı 0,18), q = %10'da bootstrap daha büyük (0,03'e karşı 0,01). Tezde "%0,5" tek sayı olarak değil,
  tohum aralığıyla (%0,26–0,75) yazılmalı.
- **MALWARE, tohum 42:** enerji kontrolü q ≤ %5'te normal trafiğe hiç dokunmuyor (yük %0), q = %10'da birden %8,9. Kontrol eşiği
  kalibrasyonda seçildiği için test dağılımıyla uyuşmamış; kaçış olmadığından ölçütü etkilemez, ama yükün q'yu izlemediği bir
  durum olarak not edildi (bu ailede tohum 1 ve 2'de yük %3,6 ve %1,8).
- Plandaki sınırlılık geçerli: paketler bağımsız sayıldı; bağlantı düzeyinde gerçek aralık büyük ihtimalle daha geniş.

## Sızıntı denetimi (#24): test vektörünün eğitimde birebir eşi. Analiz planı (sonuçlardan ÖNCE yazıldı, 26.11.2026)

Soru: Tekrarlar temizlikte TAM satır üzerinden atıldı (tcp.seq ve tcp.ack dahil). Koşul C bu iki sütunu çıkarınca daha önce farklı
olan satırlar birebir aynı hale gelebilir; o zaman bir test satırının özellik vektörü eğitimde de bulunur (paket düzeyinde
bölmenin bilinen riski). Tezin sayıları bu "ezber" satırlarına mı dayanıyor, yoksa eğitimde benzeri olmayan satırlarda da
geçerli mi?

- **Kod:** `src/leakage_check.py` (model eğitimi yok, CPU; veri seti gerektiği için Kaggle'da). İki adım:
  1. **Eş bayrakları** (veriyle): yükleyici, koşul ve bölme `two_signal_C_seq_ack_yok.json`'daki ayarlarla aynen kurulur
     (cap 40.000, tohum 42, kalibrasyon %10, çakışmalar atılmış). Kurulan test indeksleri satır dosyalarındaki `test_index`
     ile birebir karşılaştırılır; tutmazsa betik durur. Her aile için o katlamanın eğitim kümesi (fit + kalibrasyon; ikisini de
     model ya da eşikler görüyor) alınır; her test satırının koşul C vektörü (32 sütun) eğitimde birebir varsa "eşi var".
     Karşılaştırma satır özeti (hash) ile yapılır; eşleşenler ayrıca sütun sütun doğrulanır. Bilinen satırlar için eşin
     kategorisinin aynı olup olmadığı da kaydedilir. Bayraklar `outputs/dnn_edgeiiot/leakage/twins_C_seq_ack_yok.npz`'ye yazılır.
  2. **Ölçümler** (bayraklar + satır dosyaları; tohum 42/1/2): eşi olan / olmayan alt kümelerde ayrı ayrı. Enerji kontrolünün
     kararları #26'daki gibi yeniden üretilir (`bootstrap_ci.decisions`).
- **Raporlanacaklar** (aile başına ve 5 aile ortalaması, tohum başına):
  1. Eşi olan payı: bilinen, bilinmeyen ve normal test satırlarında. Bilinenlerde eşin kategorisi aynı mı.
  2. Bilinen satırlarda TabM macro-F1: tümü / eşi olan / eşi olmayan.
  3. Bilinmeyen satırlarda sessiz kaçış: kontrolsüz ve enerji q = %5; tümü / eşi olan / eşi olmayan. Kaçışların ne kadarının
     eşi olan satırlardan geldiği.
  4. Normal satırlarda kontrolün yükü (q = %5): eşi olan / olmayan.
- **Yorum çerçevesi (önceden):**
  - **Ölçüt 1, sınıflandırma:** eşi olmayan bilinen satırlarda macro-F1, tümündekinden en fazla 0,05 düşükse (5 aile ortalaması,
    her tohumda) "sınıflandırma başarısı ezbere dayanmıyor". Daha fazla düşerse fark aynen raporlanır ve tezde macro-F1 iki
    sayıyla verilir.
  - **Ölçüt 2, ana iddia:** eşi olmayan bilinmeyen satırlarda enerji kontrolü sessiz kaçışı kontrolsüz duruma göre en az yarıya
    indiriyorsa (5 aile ortalaması, her tohumda) "iki sinyal kuralı sızıntıya dayanıklı". Değilse iddia "eğitimde benzeri olan
    satırlarla sınırlı" diye düzeltilir.
  - Bir alt kümede 100'den az bilinmeyen satır kalan ailelerde oran yorumlanmaz, yalnız sayı yazılır. Eşi olan bilinmeyen
    satır, modelin bilinen bir etiketle gördüğü vektörün aynısıdır; böyle satırlarda kaçış kaçınılmazdır (girdiden ayırt
    edilemez) ve bu, etiket karışıklığı bulgusuyla (koşul C) birlikte yorumlanır.
- **Bilinen sınırlılıklar:** yalnız birebir eş aranır (yakın eş yok); paket düzeyinde ölçülür. Bağlantı düzeyinde grup bölmesi
  (#19) sızıntının en doğrudan kontrolüdür, burada yapılmaz.

### Sızıntı denetimi: sonuçlar (26.11.2026; Kaggle, koşul C, 5 aile, tohum 42/1/2; çıktı `outputs/dnn_edgeiiot/leakage/`)

Kod: `python src/leakage_check.py --data-file <csv>` (Kaggle CPU, birkaç dakika). Bölme yeniden kuruldu ve 5 ailede satır
dosyalarındaki `test_index` ile birebir tuttu (296.506 satır, 32 özellik); hash ile bulunan eşler sütun sütun doğrulandı.

**1. Eşi olan pay** (test satırlarının koşul C vektörü o katlamanın eğitiminde birebir var; 5 aile ortalaması):
bilinen **%63,7** (aile başına %60–70), normal **%74,6**, bilinmeyen **%28,6** (DDOS %14, RECON %8, WEB %32, BRUTEFORCE %44,
MALWARE %44). Bilinen satırların eşlerinin yalnız %63–79'u aynı kategoride; kalanında eğitimdeki eş BAŞKA bir kategoriyle
etiketli (koşul C'deki etiket karışıklığı bulgusunun aynısı).

**2. Alt kümelerde ölçümler** (5 aile ortalaması; tohum 42 / 1 / 2):

| | Tümü | Eşi olan | Eşi olmayan |
|---|---|---|---|
| Bilinen macro-F1 | 0,875 / 0,875 / 0,875 | 0,820 / 0,820 / 0,821 | **0,876 / 0,878 / 0,886** |
| Kontrolsüz sessiz kaçış | %2,81 / 2,35 / 2,40 | %1,72 / 1,55 / 1,46 | %3,62 / 2,95 / 3,08 |
| Enerji kaçışı, q = %5 | %0,75 / 0,26 / 0,59 | %0,54 / 0,18 / 0,39 | **%0,93 / 0,33 / 0,72** |
| Kontrolün yükü (normal), q = %5 | %3,2 / 3,6 / 3,2 | %0,4 / 0,5 / 0,4 | %11,4 / 12,8 / 11,3 |

**Önceden yazılan ölçütlere göre değerlendirme:**
1. **Sınıflandırma:** eşi olmayan bilinenlerde macro-F1 tümünden düşük değil, biraz YÜKSEK (fark −0,001 / −0,004 / −0,012;
   ölçüt ≤ 0,05) → **sağlandı**. Sınıflandırma başarısı ezbere dayanmıyor.
2. **Ana iddia:** eşi olmayan bilinmeyenlerde enerji / kontrolsüz kaçış oranı 0,26 / 0,11 / 0,23 (ölçüt ≤ 0,5) → **sağlandı**.
   İki sinyal kuralı sızıntıya dayanıklı: kaçışı eğitimde benzeri olmayan satırlarda da 4–9 kat azaltıyor.

**Betimleyici (ölçüte girmez):**
- **Eşi olan satırlar DAHA ZOR, kolay değil.** macro-F1 eşi olanlarda 0,82, olmayanlarda 0,88. Sebep: eşlerin üçte birine yakını
  eğitimde başka kategoriyle etiketli; aynı vektöre iki farklı cevap öğretilmiş. Sızıntı burada skoru şişirmiyor, etiket
  karışıklığı düşürüyor. Tezde paket düzeyi bölmenin riski "ezber" değil "aynı girdiye çelişen etiket" olarak anlatılmalı.
- **Kaçışın çoğu eşi OLMAYAN bilinmeyenlerden** (ör. tohum 42, WEB: 198 kaçışın 167'si, BRUTEFORCE: 484'ün 351'i). Yani
  kaçışlar "modelin bilinen bir etiketle gördüğü vektörün aynısı" olmaktan çok, gerçekten yeni ama normale benzeyen satırlar.
- **Analist yükü neredeyse tamamen eğitimde benzeri olmayan normal trafikten geliyor:** eşi olan normal satırlarda %0,4–0,5,
  olmayanlarda %11–13. Normal test satırlarının dörtte biri yeni vektör olduğu için ortalama %3,2–3,6'ya iniyor. Bu, zaman
  bölmesindeki analist yükü platosunun ve Modbus sahnesinin aynı mekanizması: **model yeni normali şüpheli buluyor**. Canlıda
  "yeni trafik payı" izlenmeli (kayma göstergesi, #14) ve yük bununla birlikte yorumlanmalı.
- Plandaki sınırlılık: yalnız birebir eş; paket düzeyi. Bağlantı düzeyinde grup bölmesi (#19) ayrıca gerekir.

### Kaggle ortam kaydı (#27; 26.11.2026, `outputs/dnn_edgeiiot/kaggle_environment.json`)

Python 3.13.16, numpy 2.1.3, pandas 2.3.3, scipy 1.16.3, scikit-learn 1.6.1, torch 2.11.0+cu130 (CUDA 13.0), Tesla T4,
4 CPU. Bu, 26.11.2026'daki Kaggle imajıdır; Ekim'deki koşular daha eski bir imajda yapılmış olabilir (Kaggle imajı
sabitlenmedi; o koşuların sürümleri kayıtlı değil, bu kayıt yaklaşık bir referanstır). `tabm` bu oturumda kurulu değildi
(sızıntı denetimi gerektirmiyor; `requirements.txt`'de yok, TabM deneylerinde ayrıca kuruluyor). Bundan sonraki sonuç
JSON'ları kendi `runtime` alanını taşır.

## Sütun hizası ve değer aralığı denetimi (19.10.2026)

Kod: `src/audit_dnn_edgeiiot.py`, çıktı: `outputs/dnn_edgeiiot/audit/audit.json`. Ham verideki 15 etiketin her biri için 6 kontrol (zaman damgası, IP, port 0–65535, 0/1 bayrak, ARP alanları, sayısal sütunlarda metin). İhlal yalnızca DDoS_UDP (zaman %100) ve MITM'de (zaman %100, port %30, bayrak %19); Normal'de %0,11 bayrak ihlali (önemsiz); diğer 12 saldırı türünde %0. Bu iki tür bulgu 7 gereği atıldı.

## Çalıştırma

```bash
pip install tabm rtdl_num_embeddings   # yalnızca TabM için (torch gerekir)
# Hızlı deneme
python src/model_dnn_edgeiiot.py --data-file <DNN-EdgeIIoT-dataset.csv> --quick --drop-conflicts \
    --out-dir outputs_quick/dnn_edgeiiot --work-dir work/quick_dnn_edgeiiot
# Asıl deney (6 model, GPU önerilir)
python src/model_dnn_edgeiiot.py --data-file <csv> --drop-conflicts --tune --shap --gpu
# Kontroller
python src/ablation_dnn_edgeiiot.py    --data-file <csv>
python src/split_check_dnn_edgeiiot.py --data-file <csv>
python src/audit_dnn_edgeiiot.py       --data-file <csv>
python src/cost_dnn_edgeiiot.py        --data-file <csv> --work-dir <asıl deneyin work dizini>
pip install lime shap
python src/xai_faithfulness_dnn_edgeiiot.py --data-file <csv> --model RF   # ve --model DT
python src/xai_faithfulness_dnn_edgeiiot.py --data-file <csv> --model RF --tag A_tam_nodisc --lime-no-discretize \
    --drop-one-from outputs/dnn_edgeiiot/xai_faithfulness/faithfulness_RF_A_tam.json
python src/xai_faithfulness_summary_dnn_edgeiiot.py
# Bilinmeyen Kararının Açıklanması (XAI-2); önce dss_guard.py satır dosyaları gerekir
python src/xai_unknown_decision.py --dataset dnn_edgeiiot --data-file <csv> --params-from metrics --families BRUTEFORCE,WEB
# Kaçışların Karşı-Olgusal Açıklaması (XAI-3); önce xai_unknown_decision.py (kayıtlı TabM ve Shapley değerleri)
python src/xai_escape_counterfactual.py --dataset dnn_edgeiiot --data-file <csv> --families BRUTEFORCE,WEB
# Derin öğrenme karşılaştırması ve tahmin süresi
python src/two_signal.py --dataset dnn_edgeiiot --data-file <csv> --classifier MCDropout --model-seed 1   # MLP / MCDropout, tohum 42, 1, 2
python src/dl_compare.py --dataset dnn_edgeiiot
python src/inference_time.py --dataset dnn_edgeiiot --data-file <csv>
# Literatür karşılaştırması (OpenMax, Mahalanobis, otokodlayıcı; 3 tohum)
python src/open_set_baselines.py --dataset dnn_edgeiiot --data-file <csv> --seeds 42,1,2
# Portsuz bekçi (koşul E)
python src/two_signal.py --dataset dnn_edgeiiot --data-file <csv> --condition E_hepsi_cikarildi --cp-config outputs/dnn_edgeiiot/cp_tune/cp_tune_C_seq_ack_yok.json
# Görülmemiş saldırı deneyi (koşullar: A_tam, C_seq_ack_yok, E_hepsi_cikarildi)
python src/open_set_lofo_dnn_edgeiiot.py --data-file <csv> --models RF,TabM --condition C_seq_ack_yok
python src/open_set_summary_dnn_edgeiiot.py
```

Çalıştırma kayıtları: `outputs/dnn_edgeiiot/logs/`.

## Canlı demo, 1. adım: özellik ön kontrolü (plan, 29.10.2026; sonuçlardan önce yazıldı)

Demo, veri setindeki PCAP'leri yeniden oynatıp paketleri tshark ile özelliğe çevirecek ve WEB'i hiç görmemiş LOFO modeline
(`outputs/dnn_edgeiiot/xai_unknown_decision/models/TabM_WEB_C_seq_ack_yok.joblib`) verecek. Bunun anlamlı olması için
kendi çıkarıcımızın ürettiği 32 özelliğin (koşul C) veri setinin CSV'sindekiyle aynı olması gerekir.

- Araç: `src/demo/feature_check_dnn_edgeiiot.py`. Bir PCAP ve aynı kaydın arşivdeki ham CSV'si (ör. `Attack traffic/XSS attacks.pcap`
  ve `XSS_attack.csv`; ayrıca bir normal cihaz çifti) karşılaştırılır.
- Normalleştirme: onaltılık → tam sayı, True/False → 1/0, boş → 0, çok değerli alanda ilk değer. Hangi kuralların gerektiği raporlanır.
- Ölçüler: satır sayıları; satır sayıları eşitse özellik başına sıra hizalı birebir eşleşme oranı ve uyuşmazlık örnekleri;
  değer dağılımları; 34 özellikli vektörlerin CSV'de birebir karşılığı olma oranı.
- Karar kuralı: modelin kullandığı her özellik için birebir eşleşme ≥ %99 ise çıkarıcı doğrudan kullanılır. Altında kalan
  özellikler için (ör. CSV'de sayısal görünen `dns.qry.name`, `http.response`) yazarların dönüşümü örneklerden çıkarılıp
  çıkarıcıya eklenir ve kontrol tekrarlanır; çıkarılamazsa o özellik demoda sabit tutulur ve bu tezde sınırlama olarak yazılır.
- Not: bu kontrol, demonun sınıflandırma başarısını değil, yalnız girdilerin eğitimdeki temsille aynı olup olmadığını ölçer.

Çalıştırma: `python src/demo/feature_check_dnn_edgeiiot.py --pcap "<pcap>" --csv "<csv>" [--max-packets N]`

**İlk koşu (29.10.2026) ve düzeltme.** XSS (16.215 paket / CSV 15.915 satır) ve Distance (ilk 100.000 / 100.000) çiftleri
koşuldu. Sıra hizalı eşleşme 34 özelliğin yalnız 16'sında ≥ %99 çıktı; ancak değer dağılımları çoğu özellikte neredeyse aynı
(ör. Distance `tcp.len` 0: %74,78 / %74,78), yani CSV satırları PCAP sırasında değil. Ayrıca CSV tarafı çevrilmeden okunmuştu
(`tcp.flags`, `mqtt.hdrflags`, `mqtt.conflags`, `udp.port` CSV'de "hep 0" görünüyordu: onaltılık/çok değerli metin sayıya
çevrilemiyordu). Bu bir araç hatasıydı; karar kuralı değişmedi. Araca eklenenler: CSV'ye de aynı normalleştirme, çok değerli
alanlarda ilk değer, sıradan bağımsız çoklu küme eşleşmesi, özellik başına dağılım farkı (TVD) ve asıl hedefle, yani modelin
eğitildiği `DNN-EdgeIIoT-dataset.csv`'deki aynı etiketli satırlarla karşılaştırma (`--dnn-csv`, `--dnn-label`). XSS'te 300 fazla
paketin hepsi TCP dışı görünüyor (bizde `tcp.dstport` = 0 olan 1.038, CSV'de 737 satır); yazarlar bunları atmış olabilir.
Karar kuralı DNN dosyasına göre uygulanır: TVD ≤ 0,01 ve DNN satırlarının bizde birebir karşılığının yüksek olması.

**Sonuç (ikinci koşu, 29.10.2026).**
- **XSS:** Modelin eğitildiği DNN dosyasındaki 15.915 XSS satırının **%100'ünün** bizim tshark çıkarımımızda 34 özelliğiyle birebir
  karşılığı var (sıradan bağımsız çoklu küme eşleşmesi); ham CSV satırları için de %100. Yani çıkarıcı, eğitimdeki temsili
  birebir üretiyor. Yedi özellikte TVD 0,014–0,018 (kuraldaki 0,01'in biraz üstü); fark özellik çıkarımından değil paket
  seçiminden: bizde 300 fazla paket var ve bunlar TCP dışı (`udp.port` 137/123 vb., `udp.time_delta` ≠ 0). DNN dosyasında XSS
  için `udp.port` ve `udp.time_delta` hep 0, yani yazarlar bu paketleri kayda almamış.
- **Distance (normal):** İlk 100.000 paketin ham CSV ile sıradan bağımsız eşleşmesi %99,95, dağılım farkı yok (TVD ≤ 0,01).
  DNN dosyasındaki Normal satırlarla karşılaştırma bu cihaz için anlamlı değil: DNN'in 1.615.643 Normal satırı tüm cihazlardan
  geliyor (ör. `tcp.dstport` 5900, 60944 başka cihazların), bu yüzden TVD yüksek ve DNN satırlarının bu tek cihazda karşılığı
  %3,2. Ham CSV → DNN dönüşümünün birebir olduğu XSS'te gösterildiği için normal trafikte de çıkarım geçerli sayılır.
- **Karar:** Çıkarıcı (tshark alanları + normalleştirme: onaltılık → tam sayı, True/False → 1/0, boş → 0, çok değerli alanda ilk
  değer) demoda kullanılır. Açık kalan iki nokta: (1) yazarların attığı TCP dışı paketler demoda da atılacak mı (öneri: aynı
  seçim, aksi hâlde model eğitimde görmediği satırlar görür; tez metninde belirtilir); (2) `dns.qry.name` bizde metin, DNN'de
  sayısal: DNN dosyasındaki değer kümesine bakılıp aynı dönüşüm çıkarıcıya eklenecek.

