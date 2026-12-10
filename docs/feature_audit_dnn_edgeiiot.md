# Özellik denetimi: Edge-IIoTset DNN dosyasının 34 özelliği (TODO B; 09.12.2026)

Amaç: "ağ yerine olta" anlatısının temeli. Model hangi alanlara bakıyor, bu alanlar protokolde neyi ölçüyor ve hangileri
saldırının **davranışını** değil kaydın ya da oturumun **kimliğini** taşıyor? Her satırın sınıfı ya depodaki bir kanıta
ya da açıkça yazılmış protokol bilgisine dayanır; doğrudan kanıtı olmayanlar "protokol" diye işaretlenir.

## Sınıflar

- **Kimlik izi:** değeri saldırının ne yaptığından çok, hangi oturumda ya da kaydın neresinde olunduğundan gelir
  (sıra numaraları, sayaçlar, geçici portlar, kayıttaki kare numarası). Rastgele bölmede yüksek skor verir, zaman bölmesinde
  ve yeni kayıtta çöker. Model bunlarla "ezber" yapar.
- **Toplama izi:** değeri, verinin nasıl kaydedildiği ve işlendiğinden etkilenir (yazarların kodlaması, hangi paketlerin
  dosyaya alındığı, sabit kalan alanlar). Saldırı davranışını taşımaz ya da çarpık taşır.
- **Anlamlı davranış:** protokolün yaptığı işi ölçer (bayraklar, uzunluklar, mesaj türleri). Başka bir ağda da aynı
  anlamı taşıması beklenir.

## Kanıt kaynakları (`data/dnn_edgeiiot/README.md` bölümleri)

| Kısaltma | Bölüm | Ne gösterdi |
|---|---|---|
| **ABL** | Kısayol özellik ablation deneyi (19.10.2026) | `tcp.seq`+`tcp.ack` çıkınca RF macro-F1 −0,169; portlar −0,036; `mbtcp.trans_id`+`icmp.transmit_timestamp` 0,000 (tek başına şans düzeyi, 0,11); altısı birden −0,376 ve satırların %59'u başka kategoriyle aynı vektöre düşüyor |
| **ZB** | Zaman bazlı bölme kontrolü (19.10.2026) | 34 özellikli model zaman bölmesinde −0,07…−0,10, yanlış alarm %0,01 → %3,9; kısayolsuz (E) model kaybetmiyor: kayıp kısayol alanlarından |
| **XAI2** | Bilinmeyen kararının açıklanması (26.10.2026) | Enerji kararında `tcp.dstport` her grupta birinci, port payı %45–65; anlaşmazlıkta %23–42; öne çıkanlar `tcp.len`, `tcp.connection.rst`, `http.content_length`, `http.response`, `tcp.flags.ack` |
| **E** | Portsuz bekçi (26.10.2026) ve #9 zaman bölmesi, koşul E (26.11.2026) | Portlar + sayaçlar çıkınca W2'de görülmemiş normal vektör payı %21,1 → %5,5, kontrol yükü %4,4 → %1,5, ama bilinen macro-F1 0,757 → 0,640 ve normal trafikte skor bağları (kontrol düşük bütçede kör) |
| **SIZ** | Sızıntı denetimi #24 (26.11.2026) | Koşul C'de bilinen test satırlarının %63,7'sinin eğitimde birebir eşi var; eşlerin %21–37'si başka kategoride (etiket karışıklığı) |
| **ÇIK** | Canlı demo, özellik ön kontrolü (29.10.2026) | tshark çıkarımı DNN dosyasını XSS'te %100 birebir üretiyor; `dns.qry.name` CSV'de sayısal, tshark'ta metin; DNN dosyasında XSS için `udp.port` ve `udp.time_delta` hep 0 (yazarlar TCP dışı paketleri atmış) |
| **DEMO** | Run 3 ekranı, kapı oltası ön kontrolü (04.12; ilk 2.000 paket) ve tam veri deneyi (10.12; 24 PCAP, README) | Bir normal cihazın bağlantılarında hizmet kapısı tek (1883), istemci tarafında yüzlerce farklı geçici port; her normal cihaz kendi alt ağında; saldırıların hedefi 192.168.0.128:80 ve 192.168.0.170:4321/3333 |
| **USE** | Kullanım verisi (usage_data, 29.10.2026) | Koşul C'de satırların %16,25'i birden çok etiketle geçen vektörlerde (aynı 32 özellik, farklı saldırı/normal) |

## Tablo

Koşul: **A** = 34 özellik; **C** = `tcp.seq`, `tcp.ack` yok (ana deneyler ve demo); **E** = C + portlar + iki sayaç yok.

| # | Özellik | Protokolde ne ölçer | Sınıf | Kanıt | Koşul |
|---|---|---|---|---|---|
| 1 | `arp.opcode` | ARP isteği (1) mi yanıtı (2) mı | Anlamlı davranış | protokol; ARP sahteciliği (MITM) yanıtları kullanır. MITM'in her koşulda F1 = 1,0 alması temizlikten önce skoru yapay yükseltiyordu (ABL bulgu 5): ARP satırları neredeyse yalnız MITM kaydında var → kısmen **toplama izi** | A, C, E |
| 2 | `arp.hw.size` | ARP'de donanım adresi uzunluğu (Ethernet'te hep 6) | Toplama izi | protokol: bilgi taşımaz; yalnız "bu satır ARP mi" der (#1 ile aynı kayıt bağımlılığı) | A, C, E |
| 3 | `icmp.seq_le` | ICMP yankı sıra numarası (küçük-endian) | Kimlik izi | protokol: oturum içi sayaç; ICMP satırları neredeyse yalnız DDoS_ICMP kaydında. Doğrudan ablation yok | A, C, E |
| 4 | `icmp.transmit_timestamp` | ICMP zaman damgası (gönderim zamanı) | Kimlik izi | ABL: tek başına şans düzeyi, çıkarmak sonucu değiştirmiyor (84 farklı değer); E'de çıkarıldı | A, C |
| 5 | `http.content_length` | HTTP gövdesinin bayt uzunluğu | Anlamlı davranış | XAI2: anlaşmazlıkta BRUTEFORCE alarmında öne çıkan iki özellikten biri (giriş formu gönderimleri) | A, C, E |
| 6 | `http.response` | Paket HTTP yanıtı mı | Anlamlı davranış | XAI2: WEB alarmında birinci; ÇIK: CSV'de sayısal kodlu, çıkarıcı normalleştiriyor | A, C, E |
| 7 | `tcp.ack` | Göreli onay numarası (oturum içinde konum) | **Kimlik izi** | ABL: seq ile birlikte −0,169 (en büyük kısayol); ZB: zaman bölmesindeki kaybın kaynağı; koşul C ve demo bu yüzden çıkarıyor | A |
| 8 | `tcp.connection.fin` | Bağlantı kapanışı (FIN) | Anlamlı davranış | protokol (bağlantı yaşam döngüsü) | A, C, E |
| 9 | `tcp.connection.rst` | Bağlantı sıfırlama (RST) | Anlamlı davranış | XAI2: WEB enerji kararında ikinci; BRUTEFORCE yanlış alarmlarında önde (reddedilen bağlantılar) | A, C, E |
| 10 | `tcp.connection.syn` | Bağlantı açma isteği (SYN) | Anlamlı davranış | protokol; SYN taşkını ve port taramasının imzası | A, C, E |
| 11 | `tcp.connection.synack` | Bağlantı kabulü (SYN-ACK) | Anlamlı davranış | protokol; açık port yanıtı (taramada) | A, C, E |
| 12 | `tcp.dstport` | Hedef TCP portu | **İkiye ayrılır** (aşağıda) | ABL: portlar −0,036; XAI2: enerji kararında birinci, payı %45–65; E: çıkınca görülmemiş normal %21 → %5,5 ama bilinen F1 düşüyor; DEMO: hizmet kapısı + geçici port karışımı | A, C |
| 13 | `tcp.flags` | TCP bayraklarının tamamı (onaltılık) | Anlamlı davranış | protokol; ÇIK: onaltılık → tam sayı normalleştirmesi gerekti | A, C, E |
| 14 | `tcp.flags.ack` | ACK bayrağı | Anlamlı davranış | XAI2: BRUTEFORCE yanlış alarmlarında ve WEB'de sessiz kaçanlarda önde | A, C, E |
| 15 | `tcp.len` | TCP yükünün bayt uzunluğu | Anlamlı davranış | XAI2: BRUTEFORCE enerji kararında ikinci; demoda bağlantı kuralı (içerikli paket) bu alana dayanıyor | A, C, E |
| 16 | `tcp.seq` | Göreli sıra numarası (oturum içinde konum) | **Kimlik izi** | ABL ve ZB (bkz. #7) | A |
| 17 | `udp.port` | UDP portu (çok değerli alanda ilki) | **İkiye ayrılır** (bkz. #12) | ABL: portlarla birlikte; ÇIK: XSS'te DNN dosyasında hep 0 (TCP dışı paketler atılmış) → ayrıca **toplama izi** | A, C |
| 18 | `udp.time_delta` | Aynı UDP konuşmasında önceki pakete göre süre | Toplama izi | ÇIK: XSS'te DNN dosyasında hep 0; değeri kayıt hızına ve hangi paketlerin dosyaya alındığına bağlı | A, C, E |
| 19 | `dns.qry.name` | DNS sorgusundaki alan adı | Toplama izi | ÇIK: DNN dosyasında sayısal kodlu (yazarların dönüşümü), tshark'ta metin; dönüşüm bilinmiyor → demoda açık nokta | A, C, E |
| 20 | `dns.qry.qu` | mDNS "tekil yanıt" sorgu biti | Anlamlı davranış | protokol (mDNS) | A, C, E |
| 21 | `dns.retransmission` | DNS yeniden gönderimi mi | Anlamlı davranış | protokol | A, C, E |
| 22 | `dns.retransmit_request` | Yeniden gönderilen DNS isteği mi | Anlamlı davranış | protokol | A, C, E |
| 23 | `dns.retransmit_request_in` | Yeniden gönderilen isteğin **kayıttaki kare numarası** | **Kimlik izi** | protokol: değer kaydın kendisindeki konumdur (Wireshark'ın kare referansı), trafiğin davranışı değil. Doğrudan ablation yok; koşul E'de bile duruyor → **aday** | A, C, E |
| 24 | `mqtt.conflag.cleansess` | MQTT bağlanırken "temiz oturum" bayrağı | Anlamlı davranış | protokol (normal cihazların MQTT'si) | A, C, E |
| 25 | `mqtt.conflags` | MQTT bağlantı bayrakları (onaltılık) | Anlamlı davranış | protokol; ÇIK: normalleştirme gerekti | A, C, E |
| 26 | `mqtt.hdrflags` | MQTT sabit başlık bayrakları | Anlamlı davranış | protokol; ÇIK: normalleştirme gerekti | A, C, E |
| 27 | `mqtt.len` | MQTT mesajının kalan uzunluğu | Anlamlı davranış | protokol | A, C, E |
| 28 | `mqtt.msgtype` | MQTT mesaj türü (CONNECT, PUBLISH, …) | Anlamlı davranış | protokol | A, C, E |
| 29 | `mqtt.proto_len` | MQTT protokol adı uzunluğu | Toplama izi | protokol: MQTT sürümünde sabit (4); bilgi taşımaz | A, C, E |
| 30 | `mqtt.topic_len` | MQTT konu adı uzunluğu | Anlamlı davranış, kısmen **kimlik izi** | protokol: konu adı cihaza özgü (ör. sensör adı); uzunluğu cihazı ele verebilir | A, C, E |
| 31 | `mqtt.ver` | MQTT protokol sürümü | Toplama izi | protokol: ağdaki cihazlarda sabit | A, C, E |
| 32 | `mbtcp.len` | Modbus/TCP mesaj uzunluğu | Anlamlı davranış | protokol | A, C, E |
| 33 | `mbtcp.trans_id` | Modbus işlem kimliği (istek–yanıt sayacı) | Kimlik izi | ABL: tek başına şans düzeyi (22 farklı değer), çıkarmak sonucu değiştirmiyor; E'de çıkarıldı | A, C |
| 34 | `mbtcp.unit_id` | Modbus birim (cihaz) kimliği | Anlamlı davranış, kısmen **kimlik izi** | protokol: hangi cihazla konuşulduğu; tek cihazlı kayıtta sabit | A, C, E |

Özet (34 özellik = 6 + 5 + 21 + 2): **kimlik izi 6** (`tcp.seq`, `tcp.ack`, `icmp.seq_le`, `icmp.transmit_timestamp`,
`dns.retransmit_request_in`, `mbtcp.trans_id`); **toplama izi 5** (`arp.hw.size`, `udp.time_delta`, `dns.qry.name`,
`mqtt.proto_len`, `mqtt.ver`); **anlamlı davranış 21** (`arp.opcode` kısmen toplama izi; `mqtt.topic_len` ve `mbtcp.unit_id`
kısmen kimlik izi); **ikiye ayrılan 2** (`tcp.dstport`, `udp.port`: hizmet kapısı = anlamlı davranış, geçici port = kimlik
izi; `udp.port` ayrıca toplama izi). Ablation ile **doğrudan** sınanan yalnız 6 alan var (ABL: seq, ack, iki port, iki sayaç);
diğer sınıflar protokol bilgisine ve dolaylı kanıta (XAI2, ÇIK, DEMO) dayanıyor.

## `tcp.dstport` (ve `udp.port`) neden ikiye ayrılmalı

Paket düzeyindeki "hedef port", paketin yönüne göre iki farklı şeydir:
- İstemciden sunucuya giden pakette **hizmet kapısı**dır: cihazın asıl işi (MQTT 1883, Modbus 502, HTTP 80). Bir cihazın
  hizmet kapısı az ve kararlıdır (DEMO: her normal cihaz tek bir 1883). Bu **anlamlı davranıştır** ve kapı oltasının
  dayandığı bilgi budur.
- Sunucudan istemciye dönen pakette **geçici port**tur: işletim sisteminin her bağlantı için rastgele seçtiği numara
  (DEMO: tek bir sensörde yüzlerce farklı değer). Bu **kimlik izidir**: kayıt ilerledikçe yeni değerler gelir (ZB'deki
  kaybın bir kısmı, E'deki "görülmemiş normal vektör" payının %21 → %5,5 düşmesi), model eğitimdeki değerleri ezberler.

Model iki anlamı ayırt edemiyor: aynı sütunda karışık geliyorlar. XAI2'nin "enerji kararının yarısından fazlası porta
dayanıyor" bulgusu bu yüzden çift okunur: kısmen gerçek bilgi (alışılmadık hizmet kapısı), kısmen ezber (görülmemiş geçici
port). Koşul E sütunu bütünüyle attığı için iki anlamı birlikte kaybediyor (bilinen F1 0,757 → 0,640).

**Sonuç (tez için):** port bilgisi modele ham sayı olarak değil, **bağlantı düzeyinde hizmet kapısı** olarak verilmeli
(bağlantının portu ≤ 49151 olan tarafı; SYN varsa SYN'i alan taraf). Kapı oltası bunu modelden ayrı, basit bir izin listesi
kuralı olarak yapıyor (TODO A). Ham port numarasıyla aynı kural negatif kontrol olarak çalıştırılıp yanlış alarmın neden
patladığı gösterilecek.

## Sınırlılıklar ve açık noktalar

1. Yalnız 6 alan ablation ile doğrudan sınandı. `dns.retransmit_request_in` (kare numarası) ve `icmp.seq_le` kimlik izi
   adayıdır ama koşul C ve E'de duruyor; etkileri ölçülmedi. Önerilen küçük kontrol: bu iki alan çıkarılınca koşul C'de
   bilinen macro-F1 ve kaçış değişiyor mu (yeni koşu, sonuçtan önce plan).
2. "Toplama izi" sınıfı kısmen yorum: ARP, ICMP ve DNS satırlarının neredeyse tek bir kayda (MITM, DDoS_ICMP, …) ait olması
   veri setinin kayıt düzeninden gelir; başka bir ağda bu alanların ayırt ediciliği farklı olur.
3. Paket düzeyi veri: akış düzeyinde özellikler (süre, paket sayısı, bayt oranları) yok; bağlantı ve olay düzeyi demoda
   sonradan kuruluyor.
4. DEMO satırı ilk 2.000 pakete dayanıyordu; tam veri (10.12.2026, 24 PCAP; README "Kapı oltası: deney sonuçları") bunu
   doğruladı: normal TCP hizmetleri 12 (sunucu, kapı) çifti, kapı numarası olarak yalnız 1883 / 502 / 5900; hizmet kuralıyla
   yanlış alarm %0,08, ham hedef portla %97,69 (`tcp.dstport`'un ikiye ayrılması gerekçesi). Hizmet kapısı TCP saldırılarının
   %100'ünü ayırıyor ama "80 normalde açık olsaydı" web/DDoS/tarama %0'a düşüyor: `tcp.dstport`'un ayırt ediciliğinin büyük
   kısmı test yatağının izi (yalnız yeni kapı/hedefe giden aileler: Backdoor, Ransomware, Uploading, Fingerprinting kalıyor).
