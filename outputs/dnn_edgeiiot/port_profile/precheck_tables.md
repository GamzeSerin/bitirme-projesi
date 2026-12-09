# Kapı oltası ön kontrolü: tablolar

## 1. Kayıtlar

| Kayıt | Rol | Paket | TCP | UDP | Diğer | SYN kuralı uyumu | En sık hizmet kapısı (TCP) |
|---|---|---|---|---|---|---|---|
| Backdoor | attack | 24,914 | 24,035 | 44 | 835 | %100.0 | 192.168.0.170:4321 (?) %100 |
| DDoS_HTTP | attack | 229,142 | 228,999 | 102 | 41 | %100.0 | 192.168.0.128:80 (HTTP) %100 |
| DDoS_ICMP | attack | 2,914,356 | 0 | 2 | 2,914,354 | — | — |
| DDoS_TCP | attack | 2,020,152 | 2,019,992 | 32 | 128 | %99.9 | 192.168.0.128:80 (HTTP) %100 |
| DDoS_UDP | attack | 3,215,732 | 0 | 2,898,830 | 316,902 | — | — |
| MITM | attack | 1,229 | 0 | 216 | 1,013 | — | — |
| Fingerprinting | attack | 1,176 | 270 | 91 | 815 | %0.0 | 192.168.0.170:161 (?) %1 |
| Password | attack | 1,053,893 | 1,051,618 | 501 | 1,774 | %100.0 | 192.168.0.128:80 (HTTP) %100 |
| Port_Scanning | attack | 23,329 | 19,974 | 565 | 2,790 | %100.0 | 192.168.0.128:80 (HTTP) %100 |
| Ransomware | attack | 11,030 | 9,691 | 100 | 1,239 | %100.0 | 192.168.0.170:4321 (?) %100 |
| SQL_injection | attack | 51,228 | 51,146 | 25 | 57 | %100.0 | 192.168.0.128:80 (HTTP) %100 |
| Uploading | attack | 37,644 | 37,571 | 9 | 64 | %100.0 | 192.168.0.128:80 (HTTP) %62 |
| Vulnerability_scanner | attack | 265,827 | 265,328 | 158 | 341 | %100.0 | 192.168.0.128:80 (HTTP) %100 |
| XSS | attack | 16,215 | 15,178 | 298 | 739 | %100.0 | 192.168.0.128:80 (HTTP) %99 |
| Distance | normal | 1,143,948 | 1,143,353 | 365 | 230 | %100.0 | 192.168.1.128:1883 (MQTT) %100 |
| Flame_Sensor | normal | 1,070,510 | 1,070,092 | 292 | 126 | %100.0 | 192.168.7.55:1883 (MQTT) %100 |
| Heart_Rate | normal | 170,435 | 165,006 | 5,113 | 316 | %100.0 | 192.168.3.12:1883 (MQTT) %100 |
| IR_Receiver | normal | 1,308,238 | 1,307,632 | 420 | 186 | %100.0 | 192.168.5.46:1883 (MQTT) %100 |
| Modbus | normal | 159,514 | 155,543 | 3,093 | 878 | %100.0 | 192.168.7.55:502 (Modbus) %92 |
| Soil_Moisture | normal | 1,200,751 | 1,191,780 | 7,927 | 1,044 | %100.0 | 192.168.8.104:1883 (MQTT) %100 |
| Sound_Sensor | normal | 1,513,318 | 1,512,739 | 409 | 170 | %100.0 | 192.168.6.100:1883 (MQTT) %100 |
| Temperature_and_Humidity | normal | 1,629,749 | 1,332,428 | 15,622 | 281,699 | %100.0 | 192.168.0.128:1883 (MQTT) %100 |
| Water_Level | normal | 2,302,497 | 2,294,823 | 7,154 | 520 | %100.0 | 192.168.4.30:1883 (MQTT) %100 |
| phValue | normal | 759,665 | 746,202 | 12,749 | 714 | %100.0 | 192.168.2.116:1883 (MQTT) %100 |

## 2. Normal hizmet kapıları (TCP)

| Sunucu | Port | Paket |
|---|---|---|
| 192.168.4.30 | 1883 | 2,294,796 |
| 192.168.6.100 | 1883 | 1,512,739 |
| 192.168.0.128 | 1883 | 1,330,654 |
| 192.168.5.46 | 1883 | 1,307,627 |
| 192.168.8.104 | 1883 | 1,191,780 |
| 192.168.1.128 | 1883 | 1,143,353 |
| 192.168.7.55 | 1883 | 1,070,092 |
| 192.168.2.116 | 1883 | 746,202 |
| 192.168.3.12 | 1883 | 165,006 |
| 192.168.7.55 | 502 | 143,510 |
| 192.168.7.55 | 5900 | 10,288 |
| 192.168.0.128 | 502 | 3,490 |

## 2b. Normal hizmet kapıları (UDP, ayrı)

| Sunucu | Port | Paket |
|---|---|---|
| 192.168.0.152 | 1025 | 12,189 |
| 192.168.2.1 | 53 | 11,840 |
| 192.168.8.1 | 53 | 7,680 |
| 192.168.4.1 | 53 | 6,452 |
| 192.168.3.1 | 53 | 4,720 |
| 224.0.0.251 | 5353 | 4,264 |
| 192.168.0.1 | 53 | 3,393 |
| 192.168.7.1 | 53 | 1,472 |
| 192.168.0.255 | 137 | 298 |
| 192.168.0.128 | 5900 | 91 |
| 196.200.160.123 | 123 | 84 |
| 160.119.193.252 | 123 | 81 |
| 197.84.150.123 | 123 | 77 |
| 143.107.229.210 | 123 | 72 |
| 168.167.71.131 | 123 | 67 |
| 192.168.5.1 | 53 | 42 |
| 192.168.3.255 | 137 | 36 |
| 192.168.8.255 | 137 | 28 |
| 194.0.5.123 | 123 | 22 |
| 255.255.255.255 | 67 | 19 |

Normal alt ağlar: 0.0.0, 146.101.60, 160.119.216, 192.168.0, 192.168.1, 192.168.2, 192.168.3, 192.168.4, 192.168.5, 192.168.6, 192.168.7, 192.168.8, 194.0.5, 196.200.160, 197.82.150, 197.84.150, 224.0.0, 255.255.255

192.168.0.128'in normal trafikte kullandığı kapılar: TCP [502, 1883], UDP [5900]

## 3. Saldırıların hedefleri ve kapıları

| Saldırı | Aile | Proto | Hedef | Port | Pay | Hedef IP normalde var | Alt ağ normalde var | Bu IP:port normalde açık | Port normalde herhangi yerde |
|---|---|---|---|---|---|---|---|---|---|
| Backdoor | MALWARE | tcp | 192.168.0.170 | 4321  | %100 | HAYIR | evet | HAYIR | HAYIR |
| Backdoor | MALWARE | udp | 192.168.0.1 | 53 DNS | %55 | evet | evet | evet | evet |
| Backdoor | MALWARE | udp | 224.0.0.251 | 5353 mDNS | %20 | evet | evet | evet | evet |
| Backdoor | MALWARE | udp | 192.168.0.255 | 138  | %18 | evet | evet | HAYIR | evet |
| Backdoor | MALWARE | udp | 192.168.0.255 | 137  | %7 | evet | evet | evet | evet |
| DDoS_HTTP | DDOS | tcp | 192.168.0.128 | 80 HTTP | %100 | evet | evet | HAYIR | HAYIR |
| DDoS_HTTP | DDOS | udp | 192.168.0.152 | 1025  | %87 | evet | evet | evet | evet |
| DDoS_HTTP | DDOS | udp | 239.255.255.250 | 1900  | %8 | HAYIR | HAYIR | HAYIR | HAYIR |
| DDoS_HTTP | DDOS | udp | 192.168.0.1 | 53 DNS | %2 | evet | evet | evet | evet |
| DDoS_HTTP | DDOS | udp | 196.200.131.160 | 123 NTP | %2 | HAYIR | HAYIR | evet | evet |
| DDoS_ICMP | DDOS | udp | 192.168.0.1 | 53 DNS | %100 | evet | evet | evet | evet |
| DDoS_TCP | DDOS | tcp | 192.168.0.128 | 80 HTTP | %100 | evet | evet | HAYIR | HAYIR |
| DDoS_TCP | DDOS | udp | 192.168.0.1 | 53 DNS | %50 | evet | evet | evet | evet |
| DDoS_TCP | DDOS | udp | 196.200.160.123 | 123 NTP | %9 | evet | evet | evet | evet |
| DDoS_TCP | DDOS | udp | 41.220.128.73 | 123 NTP | %6 | HAYIR | HAYIR | evet | evet |
| DDoS_TCP | DDOS | udp | 196.21.206.2 | 123 NTP | %3 | HAYIR | HAYIR | evet | evet |
| DDoS_TCP | DDOS | udp | 102.222.100.153 | 123 NTP | %3 | HAYIR | HAYIR | HAYIR | evet |
| DDoS_TCP | DDOS | udp | 102.222.102.153 | 123 NTP | %3 | HAYIR | HAYIR | HAYIR | evet |
| DDoS_TCP | DDOS | udp | 160.119.193.252 | 123 NTP | %3 | HAYIR | HAYIR | evet | evet |
| DDoS_TCP | DDOS | udp | 169.239.132.102 | 123 NTP | %3 | HAYIR | HAYIR | HAYIR | evet |
| DDoS_UDP | DDOS | udp | 192.168.0.128 | 0  | %100 | evet | evet | HAYIR | HAYIR |
| MITM | SPOOFING | udp | 224.0.0.251 | 5353 mDNS | %70 | evet | evet | evet | evet |
| MITM | SPOOFING | udp | 224.0.0.252 | 5355  | %18 | evet | evet | evet | evet |
| MITM | SPOOFING | udp | 255.255.255.255 | 67 DHCP | %9 | evet | evet | evet | evet |
| MITM | SPOOFING | udp | 192.46.210.39 | 123 NTP | %2 | HAYIR | HAYIR | HAYIR | evet |
| MITM | SPOOFING | udp | 192.168.0.255 | 137  | %1 | evet | evet | evet | evet |
| Fingerprinting | RECON | udp | 192.168.0.170 | 53 DNS | %91 | HAYIR | evet | HAYIR | evet |
| Fingerprinting | RECON | udp | 192.168.0.255 | 137  | %7 | evet | evet | evet | evet |
| Fingerprinting | RECON | udp | 192.168.0.255 | 138  | %1 | evet | evet | HAYIR | evet |
| Fingerprinting | RECON | udp | 224.0.0.251 | 5353 mDNS | %1 | evet | evet | evet | evet |
| Password | BRUTEFORCE | tcp | 192.168.0.128 | 80 HTTP | %100 | evet | evet | HAYIR | HAYIR |
| Password | BRUTEFORCE | udp | 196.10.52.58 | 123 NTP | %21 | HAYIR | HAYIR | evet | evet |
| Password | BRUTEFORCE | udp | 192.168.0.1 | 53 DNS | %20 | evet | evet | evet | evet |
| Password | BRUTEFORCE | udp | 196.10.52.57 | 123 NTP | %18 | HAYIR | HAYIR | HAYIR | evet |
| Password | BRUTEFORCE | udp | 168.167.71.138 | 123 NTP | %8 | HAYIR | HAYIR | HAYIR | evet |
| Password | BRUTEFORCE | udp | 84.2.46.19 | 123 NTP | %7 | HAYIR | HAYIR | HAYIR | evet |
| Password | BRUTEFORCE | udp | 197.82.150.123 | 123 NTP | %4 | evet | evet | evet | evet |
| Password | BRUTEFORCE | udp | 192.168.0.255 | 138  | %4 | evet | evet | HAYIR | evet |
| Password | BRUTEFORCE | udp | 239.255.255.250 | 1900  | %4 | HAYIR | HAYIR | HAYIR | HAYIR |
| Port_Scanning | RECON | tcp | 192.168.0.128 | 80 HTTP | %100 | evet | evet | HAYIR | HAYIR |
| Port_Scanning | RECON | udp | 224.0.0.251 | 5353 mDNS | %65 | evet | evet | evet | evet |
| Port_Scanning | RECON | udp | 196.200.131.160 | 123 NTP | %22 | HAYIR | HAYIR | evet | evet |
| Port_Scanning | RECON | udp | 192.168.0.255 | 137  | %7 | evet | evet | evet | evet |
| Port_Scanning | RECON | udp | 192.168.0.128 | 5900  | %6 | evet | evet | evet | evet |
| Ransomware | MALWARE | tcp | 192.168.0.170 | 4321  | %100 | HAYIR | evet | HAYIR | HAYIR |
| Ransomware | MALWARE | udp | 192.168.0.1 | 53 DNS | %63 | evet | evet | evet | evet |
| Ransomware | MALWARE | udp | 193.106.144.6 | 123 NTP | %18 | HAYIR | HAYIR | HAYIR | evet |
| Ransomware | MALWARE | udp | 192.168.0.255 | 138  | %11 | evet | evet | HAYIR | evet |
| Ransomware | MALWARE | udp | 224.0.0.251 | 5353 mDNS | %5 | evet | evet | evet | evet |
| Ransomware | MALWARE | udp | 160.119.238.171 | 123 NTP | %1 | HAYIR | HAYIR | HAYIR | evet |
| Ransomware | MALWARE | udp | 196.192.32.7 | 123 NTP | %1 | HAYIR | HAYIR | HAYIR | evet |
| Ransomware | MALWARE | udp | 41.220.128.73 | 123 NTP | %1 | HAYIR | HAYIR | evet | evet |
| SQL_injection | WEB | tcp | 192.168.0.128 | 80 HTTP | %100 | evet | evet | HAYIR | HAYIR |
| SQL_injection | WEB | udp | 239.255.255.250 | 1900  | %64 | HAYIR | HAYIR | HAYIR | HAYIR |
| SQL_injection | WEB | udp | 196.10.52.57 | 123 NTP | %36 | HAYIR | HAYIR | HAYIR | evet |
| Uploading | WEB | tcp | 192.168.0.128 | 80 HTTP | %62 | evet | evet | HAYIR | HAYIR |
| Uploading | WEB | tcp | 192.168.0.170 | 3333  | %38 | HAYIR | evet | HAYIR | HAYIR |
| Uploading | WEB | udp | 194.0.5.123 | 123 NTP | %78 | evet | evet | evet | evet |
| Uploading | WEB | udp | 192.168.0.255 | 138  | %11 | evet | evet | HAYIR | evet |
| Uploading | WEB | udp | 224.0.0.251 | 5353 mDNS | %11 | evet | evet | evet | evet |
| Vulnerability_scanner | RECON | tcp | 192.168.0.128 | 80 HTTP | %100 | evet | evet | HAYIR | HAYIR |
| Vulnerability_scanner | RECON | udp | 192.168.0.1 | 53 DNS | %32 | evet | evet | evet | evet |
| Vulnerability_scanner | RECON | udp | 41.223.244.123 | 123 NTP | %16 | HAYIR | HAYIR | evet | evet |
| Vulnerability_scanner | RECON | udp | 160.119.193.252 | 123 NTP | %13 | HAYIR | HAYIR | evet | evet |
| Vulnerability_scanner | RECON | udp | 196.10.52.58 | 123 NTP | %8 | HAYIR | HAYIR | evet | evet |
| Vulnerability_scanner | RECON | udp | 196.200.131.160 | 123 NTP | %7 | HAYIR | HAYIR | evet | evet |
| Vulnerability_scanner | RECON | udp | 197.82.150.123 | 123 NTP | %6 | evet | evet | evet | evet |
| Vulnerability_scanner | RECON | udp | 239.255.255.250 | 1900  | %4 | HAYIR | HAYIR | HAYIR | HAYIR |
| Vulnerability_scanner | RECON | udp | 224.0.0.251 | 5353 mDNS | %3 | evet | evet | evet | evet |
| XSS | WEB | tcp | 192.168.0.128 | 80 HTTP | %99 | evet | evet | HAYIR | HAYIR |
| XSS | WEB | udp | 239.255.255.250 | 1900  | %87 | HAYIR | HAYIR | HAYIR | HAYIR |
| XSS | WEB | udp | 192.168.0.255 | 137  | %6 | evet | evet | evet | evet |
| XSS | WEB | udp | 160.119.238.171 | 123 NTP | %5 | HAYIR | HAYIR | HAYIR | evet |
| XSS | WEB | udp | 192.168.0.1 | 53 DNS | %1 | evet | evet | evet | evet |

## Kaggle günlüğü (özet)

```
24 PCAP bulundu (2.2 GB)
  attack  Backdoor                     MALWARE           6.7 MB  Edge-IIoTset dataset/Attack traffic/Backdoor_attack.pcap
  attack  DDoS_HTTP                    DDOS             28.3 MB  Edge-IIoTset dataset/Attack traffic/DDoS HTTP Flood Attacks.pcap
  attack  DDoS_ICMP                    DDOS            212.4 MB  Edge-IIoTset dataset/Attack traffic/DDoS ICMP Flood Attacks.pcap
  attack  DDoS_TCP                     DDOS            282.6 MB  Edge-IIoTset dataset/Attack traffic/DDoS TCP SYN Flood Attacks.pcap
  attack  DDoS_UDP                     DDOS            247.6 MB  Edge-IIoTset dataset/Attack traffic/DDoS UDP Flood Attacks.pcap
  attack  MITM                         SPOOFING          0.1 MB  Edge-IIoTset dataset/Attack traffic/MITM (ARP spoofing + DNS) Attack.pcap
  attack  Fingerprinting               RECON             0.1 MB  Edge-IIoTset dataset/Attack traffic/OS Fingerprinting attack.pcap
  attack  Password                     BRUTEFORCE      194.6 MB  Edge-IIoTset dataset/Attack traffic/Password attacks.pcap
  attack  Port_Scanning                RECON             1.8 MB  Edge-IIoTset dataset/Attack traffic/Port Scanning attack.pcap
  attack  Ransomware                   MALWARE           2.8 MB  Edge-IIoTset dataset/Attack traffic/Ransomware attack.pcap
  attack  SQL_injection                WEB               8.2 MB  Edge-IIoTset dataset/Attack traffic/SQL injection attack.pcap
  attack  Uploading                    WEB               5.5 MB  Edge-IIoTset dataset/Attack traffic/Uploading attack.pcap
  attack  Vulnerability_scanner        RECON           140.4 MB  Edge-IIoTset dataset/Attack traffic/Vulnerability scanner attack.pcap
  attack  XSS                          WEB               2.1 MB  Edge-IIoTset dataset/Attack traffic/XSS attacks.pcap
  normal  Distance                     BENIGN           85.4 MB  Edge-IIoTset dataset/Normal traffic/Distance/Distance.pcap
  normal  Flame_Sensor                 BENIGN           79.7 MB  Edge-IIoTset dataset/Normal traffic/Flame_Sensor/Flame_Sensor.pcap
  normal  Heart_Rate                   BENIGN           12.8 MB  Edge-IIoTset dataset/Normal traffic/Heart_Rate/Heart_Rate.pcap
  normal  IR_Receiver                  BENIGN           96.9 MB  Edge-IIoTset dataset/Normal traffic/IR_Receiver/IR_Receiver.pcap
  normal  Modbus                       BENIGN           21.0 MB  Edge-IIoTset dataset/Normal traffic/Modbus/Modbus.pcap
  normal  Soil_Moisture                BENIGN           89.8 MB  Edge-IIoTset dataset/Normal traffic/Soil_Moisture/Soil_Moisture.pcap
  normal  Sound_Sensor                 BENIGN          112.1 MB  Edge-IIoTset dataset/Normal traffic/Sound_Sensor/Sound_Sensor.pcap
  normal  Temperature_and_Humidity     BENIGN          345.9 MB  Edge-IIoTset dataset/Normal traffic/Temperature_and_Humidity/Temperature_and_Humidity.pcap
  normal  Water_Level                  BENIGN          172.5 MB  Edge-IIoTset dataset/Normal traffic/Water_Level/Water_Level.pcap
  normal  phValue                      BENIGN           56.5 MB  Edge-IIoTset dataset/Normal traffic/phValue/phValue.pcap
  Backdoor                         24,914 paket (TCP 24,035 UDP 44) 1.3 sn; SYN kuralı uyumu 1.0
  DDoS_HTTP                       229,142 paket (TCP 228,999 UDP 102) 9.2 sn; SYN kuralı uyumu 1.0
  DDoS_ICMP                     2,914,356 paket (TCP 0 UDP 2) 67.1 sn; SYN kuralı uyumu None
  DDoS_TCP                      2,020,152 paket (TCP 2,019,992 UDP 32) 79.1 sn; SYN kuralı uyumu 0.9989
  DDoS_UDP                      3,215,732 paket (TCP 0 UDP 2,898,830) 81.0 sn; SYN kuralı uyumu None
  MITM                              1,229 paket (TCP 0 UDP 216) 0.2 sn; SYN kuralı uyumu None
  Fingerprinting                    1,176 paket (TCP 270 UDP 91) 0.2 sn; SYN kuralı uyumu 0.0
  Password                      1,053,893 paket (TCP 1,051,618 UDP 501) 44.3 sn; SYN kuralı uyumu 1.0
  Port_Scanning                    23,329 paket (TCP 19,974 UDP 565) 0.9 sn; SYN kuralı uyumu 1.0
  Ransomware                       11,030 paket (TCP 9,691 UDP 100) 0.6 sn; SYN kuralı uyumu 1.0
  SQL_injection                    51,228 paket (TCP 51,146 UDP 25) 2.2 sn; SYN kuralı uyumu 1.0
  Uploading                        37,644 paket (TCP 37,571 UDP 9) 1.7 sn; SYN kuralı uyumu 1.0
  Vulnerability_scanner           265,827 paket (TCP 265,328 UDP 158) 14.8 sn; SYN kuralı uyumu 1.0
  XSS                              16,215 paket (TCP 15,178 UDP 298) 0.8 sn; SYN kuralı uyumu 1.0
  Distance                      1,143,948 paket (TCP 1,143,353 UDP 365) 37.9 sn; SYN kuralı uyumu 1.0
  Flame_Sensor                  1,070,510 paket (TCP 1,070,092 UDP 292) 34.4 sn; SYN kuralı uyumu 1.0
  Heart_Rate                      170,435 paket (TCP 165,006 UDP 5,113) 5.6 sn; SYN kuralı uyumu 1.0
  IR_Receiver                   1,308,238 paket (TCP 1,307,632 UDP 420) 43.3 sn; SYN kuralı uyumu 1.0
  Modbus                          159,514 paket (TCP 155,543 UDP 3,093) 5.6 sn; SYN kuralı uyumu 1.0
  Soil_Moisture                 1,200,751 paket (TCP 1,191,780 UDP 7,927) 39.2 sn; SYN kuralı uyumu 1.0
  Sound_Sensor                  1,513,318 paket (TCP 1,512,739 UDP 409) 48.0 sn; SYN kuralı uyumu 1.0
  Temperature_and_Humidity      1,629,749 paket (TCP 1,332,428 UDP 15,622) 55.0 sn; SYN kuralı uyumu 1.0
  Water_Level                   2,302,497 paket (TCP 2,294,823 UDP 7,154) 76.6 sn; SYN kuralı uyumu 1.0
  phValue                         759,665 paket (TCP 746,202 UDP 12,749) 24.8 sn; SYN kuralı uyumu 1.0
```
