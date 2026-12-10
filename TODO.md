# Yapılacaklar (güncel: 9 Aralık 2026)

Bu dosya iş listesidir. Sonuçlar ve analiz planları README'lerde kalır (`data/dnn_edgeiiot/README.md`); burada yalnız ne
yapılacağı, sırası ve kimde olduğu durur. Teslim: 25 Aralık 2026.

## Bitenler (bilgi için)
- #12 Gülsu'ya mesaj · #13 PostgreSQL · #14 web arayüzü (Simurg; üç gösterge: saldırı yakalama %98,7, yanlış alarm %0,21,
  yeni cihaz 63 soru; bağlantı çift sayım hatası düzeltildi)
- #18 baz modeller · #24 sızıntı denetimi · #26 güven aralıkları · #27 yazılım sürümleri · #9 portsuz (E) zaman deneyi
- Run 2 (konsey halkası gerçek üye oylarıyla) · XAI-2/XAI-3 kodu analist kartına bağlandı
- İkiz kontrolü: paket havuzu birebir kurulamadı (353.159 ≠ 352.270; paket kaydedilmemiş ara kod sürümüyle üretilmiş).
  Yeniden eğitim YOK; beş olası havuz pakette, kart "yenilik (5/5'te yok) / görüldü (5/5) / belirsiz (k/5)" diyor; en yakın
  örnek gösterilmiyor (uyum %56). Uyarıların %99,95'i beş havuzun hiçbirinde yok.

## Şu an (#15)
1. Karşı-olgu vektörleri için beş havuz duyarlılık ölçümü → sonuç README'ye (TAMAMLANMA KOŞULU); ölçüt sağlanırsa kartta
   "k/5" (replay `--twin-cf`), sağlanmazsa gösterilmez.
2. Run 3: önce 50 bağlantılık deneme (süre), sonra tam oynatma. Tam Run 3 arka planda çalışırken A'ya geçilir.
3. Önizleme sayfasını (sentetik veri) güncelle; sunum yedeği olarak da kullanılır. Her büyük arayüz değişikliğinden sonra tekrar.

## Öncelik 1: danışmanın istediği yeni ana katkı ("ağ yerine olta", özelliklerin tersine mühendisliği)
**A. Kapı oltası (port profili)**
- Ön kontrol (Kaggle, tam PCAP'ler, CPU):
  - İlk adım: Kaggle'da tshark kurulumu (31.10'da apt ile çalışmıştı) kısa bir denemeyle doğrulanır.
  - Normal cihazların IP'leri ve kullandıkları HİZMET portları; saldırı PCAP'lerindeki hedeflerin bu IP'lerle örtüşmesi;
    her saldırı ailesinin hangi hizmet portlarını kullandığı (yeni kapı mı, tanıdık kapı mı). Sade tabloyla anlatılır.
  - TCP ve UDP birlikte; UDP AYRI satırda raporlanır (model UDP'yi hiç görmedi, replay UDP'yi atıyor).
  - Run 3 ekranından ipuçları (04.12): Temperature kaydı 192.168.0.x'te (sensör 192.168.0.101, MQTT sunucusu
    192.168.0.128:1883); SQL injection aynı 192.168.0.128'i port 80'den hedefliyor. 0.128 normal trafikte 80'i HİÇ
    kullanıyor mu? Kullanmıyorsa kapı oltası web saldırısını da yakalar ("port 80 yakalanmaz" sınırlılığı değişir).
    Water_Level vb. 192.168.3.x / 4.x alt ağlarında: cihaz ya da ağ (alt ağ) bazlı profil kararı ön kontrolde verilir.
- 10.12: kapı oltası tam deney sonucu README'de (K1 tutmadı: Modbus 5/5; K2, K3a/b/c tuttu; C80 ana satır).
- 09.12: kapı oltası + TabM birleşimi (Run 3) README'de: saldırıda kazanç 0 (kaçırılan 45 bağlantı kapısız), yeni
  cihazda olta +89 bağlantı (%12 → %29), yanlış alarm aynı. R2 (tam veri P1) 10.12 yapıldı: aynı sonuç; Modbus R2'de tanıdık.
- Analiz planı + ölçüt (sonuçlardan önce, ayrı commit):
  - Bağlantı = protokol + sırasız uç noktalar. Hizmet portu = SYN'i alan tarafın portu, yoksa ≤ 49151 olan; hangi
    kuralın kaç bağlantıda kullanıldığı raporlanır (PCAP'ler 20.000 pakette kesildiği için SYN eksik olabilir).
  - Profil = her cihaz için normal PCAP'lerin ilk kısmındaki (rol, protokol, hizmet portu); IP örtüşmesi yoksa ağ düzeyinde.
  - Kural: profilde olmayan kapı → analiste.
  - Ölçümler: normal trafiğin geri kalanında yanlış alarm; saldırı ailelerinde yakalama; içerik oltası + TabM ile birleşim.
  - Negatif kontrol: ham port numarası (geçici port dahil) → yanlış alarmın patladığını göster.
  - Ölçüt önerisi: normalde yanlış alarm ≤ %1; yeni kapı kullanan ailelerde (RECON / port tarama, MALWARE: backdoor,
    ransomware) yüksek yakalama; web saldırılarının (port 80) yakalanmaması beklenen sınırlılık; Modbus "cihazı tanıt" ile
    profile eklenince alarm kesilmeli.
  - Sınırlılık cümlesi: normal ve saldırı trafiği ayrı kaydedildi; sonuç "bu veri setinde" bir izin listesi (allowlist)
    gösterimidir, genellenebilirlik iddiası değildir (koşul E'de portların çıkarılma gerekçesiyle aynı risk).
- Kod: `src/demo/port_profile_dnn_edgeiiot.py` (çıkarıcının meta alanları); çıktı `outputs/dnn_edgeiiot/port_profile/`.

**B. Özellik denetimi tablosu** (09.12: ilk sürüm `docs/feature_audit_dnn_edgeiiot.md`; kapı oltası tam taraması gelince
güncellenecek; açık nokta: `dns.retransmit_request_in` ve `icmp.seq_le` kimlik izi adayı, ölçülmedi): 34 özelliğin her biri için protokolde ne ölçtüğü, sınıfı (kimlik izi / toplama izi /
anlamlı davranış) ve kanıtı (#9, ablation, etiket karışıklığı, sızıntı denetimi, XAI). `tcp.dstport`'un hizmet portu ve
geçici port olarak ikiye ayrılması burada açıklanır. Tezin bölümüne doğrudan girecek biçimde yazılır.

## Öncelik 2: demoyu "fark et → sınırla → öğren" çerçevesine tamamla
- **D. Öğren:** "cihazı tanıt" denince kapı profili güncellenir, sonraki alarm kesilir (Modbus sahnesi).
  - 09.12: KOD HAZIR (plan README'de, ayrı commit). Profil (sunucu, kapı) anahtarlı; sonraki saldırı izi OLMAYAN olaylar
    "profilde · otomatik kapandı" (Durduruldu sekmesi); saldırı izi olan olay asla kapanmaz. Prova sıfırlama: Shift+R.
    Ölçüm yapıldı (README): Modbus 7 → 3 (iki ayrı Modbus sunucusu); kural böyle kalır (kullanıcı kararı), demoda iki
    tanıtma → 7 → 2. BİTTİ.
- **C. Sınırla:** kartta "yeni kapıyı engelle / cihazı karantinaya al" kararı ve ekranda etkisi (gerçek ağ kontrolü yok;
  karar kaydı ve gösterim). Takvim kayarsa İLK kesilecek iş budur (D hikâye için daha güçlü).
  - 09.12 YAPILDI: "Kaynağı engelle" → istemci IP engelleme listesine; sonraki olaylar "Kaynak engellendi · analist",
    sayaçta "+N analist engelledi", topolojide ENGELLİ ve akış ağ geçidinde duruyor. Cihaz kartında "Tanıt" butonu.
- **E. Arayüz düzeltmeleri** (04.12'de yapılanlar: REPLAY, Türkçe başlıklar, ham eşik/değer, uyarı yönü cihaz →
  sunucu:hizmet kapısı, olay kaydında art arda aynı bağlantılar tek satır ×N, cihaz kartında hizmet kapısı / geçici port
  ayrımı ve paket/bağlantı notu, konsey ve sapma grafiği yalnız içerikli paketler; kalanlar aşağıda):
  - uyarı yönü saldırgan → hedef:hizmet portu (geçici port geri planda)
  - "Tahmin" yerine "en yakın bilinen sınıf"
  - "LIVE" yerine "REPLAY · kayıttan oynatma"
  - tek dil: Türkçe (panel başlıkları dahil)
  - olay günlüğünde her bağlantı tek satır + paket sayısı
  - konsey sayıları ham değerle ("eşik 0,0020 · değer 0,0183"); IQR birimi ekranda yok, tezde açıklanır
  - topolojide her cihazın kapıları ve yeni kapı vurgusu: 09.12 YAPILDI (gri = 1. sahnede görüldü, turuncu = YENİ,
    yeşil = analist tanıttı; cihaz kartında sunucu:kapı başına durum). Profil şimdilik 1. sahne; kapı oltası (A) sonucu
    gelince aynı alanlar tam profille dolar.
- **F. #16 sunum:** 3–5 dk (normal → bilinen → görülmemiş → yeni cihaz; fark et → sınırla → öğren); en az iki prova;
  YEDEK VİDEO KESİN (sunum günü Mac / tshark / PostgreSQL sorununa karşı). MALWARE senaryosu isteğe bağlı.

## Öncelik 3: tez (demoyla paralel)
- #25 canlıya alma kartı + değerlendirme kaydı.
- #21 "hangi iddia hangi deneyle sınandı" tablosu (tez bölümüne doğrudan girecek biçimde).
- #17 metin: hikâye "ağdan oltaya" (özelliklerin tersine mühendisliği, kimlik izlerinin ayıklanması, fark et → sınırla →
  öğren, basit oltalar + arkada açık küme modeli); yöntem/veri bölümleri; GPT incelemesindeki 6 netleştirme; kavramlar
  (distribution shift, decision policy, proxy features, subgroup reporting).
- Kısa literatür taraması: IoT cihaz davranış profilleri / izin listeleri (MUD, RFC 8520), port tabanlı anomali tespiti;
  yenilik iddiası buna göre sınırlanır.
- Tekrarlanabilirlik notu: demo paketi kaydedilmemiş ara kod sürümüyle üretildi; ikiz kontrolü beş olası havuzla çözüldü;
  #27'den sonra her sonuç dosyası yazılım sürümlerini taşıyor.

## Gamze'de
- (Bırakıldı, 09.12: #8 yeniden kalibrasyon JSON'ları. Sonuç ve karar README'de 5 aile ortalamasıyla duruyor; tezde aile
  başına ayrıntının verilmediği sınırlılık olarak yazılır.)

## İsteğe bağlı / gelecek çalışma
- Vakit kalırsa: #22 bağlantı kuralını PCAP'lerin orta/son parçalarında sına; #11 normal paketlerin çakışma diye atıldığını
  ham sayılarla doğrula.
- Tezde "gelecek çalışma": #10, #19 (bağlantı düzeyinde grup bölmesi), #23 (analist geri bildirim döngüsü deneyi), canlı ağda
  gerçek engelleme.

## Takvim
- 4–7 Aralık: #15 kapanır; kapı oltası (A) + özellik denetimi (B).
- 8–11 Aralık: öğren (D), sınırla (C), arayüz düzeltmeleri (E), sunum ve yedek video (F). **11 Aralık: demo donar.**
- 12–25 Aralık: tez yazımı, prova, düzeltmeler.
