# Kapı oltası: deney tabloları

Plan: README "Kapı oltası: deney. Analiz planı" (09.12.2026).

## 1. Normal trafiğin ikinci yarısında yanlış alarm (bağlantı başına)

| Kayıt | Proto | Bağlantı | P1 (sunucu+kapı) | P2 (kapı) | NEG (ham hedef) | C80 |
|---|---|---|---|---|---|---|
| Distance | TCP | 1 | %0.00 | %0.00 | %100.00 | %0.00 |
| Distance | UDP | 4 | %100.00 | %0.00 | %100.00 | %100.00 |
| Flame_Sensor | TCP | 7 | %0.00 | %0.00 | %100.00 | %0.00 |
| Flame_Sensor | UDP | 0 | — | — | — | — |
| Heart_Rate | TCP | 5,694 | %0.00 | %0.00 | %100.00 | %0.00 |
| Heart_Rate | UDP | 309 | %0.00 | %0.00 | %100.00 | %0.00 |
| IR_Receiver | TCP | 3 | %0.00 | %0.00 | %100.00 | %0.00 |
| IR_Receiver | UDP | 20 | %40.00 | %0.00 | %60.00 | %40.00 |
| Modbus | TCP | 5 | %100.00 | %0.00 | %100.00 | %100.00 |
| Modbus | UDP | 264 | %3.03 | %0.00 | %53.41 | %3.03 |
| Soil_Moisture | TCP | 42 | %0.00 | %0.00 | %100.00 | %0.00 |
| Soil_Moisture | UDP | 942 | %99.58 | %0.00 | %99.58 | %99.58 |
| Sound_Sensor | TCP | 1 | %0.00 | %0.00 | %100.00 | %0.00 |
| Sound_Sensor | UDP | 4 | %0.00 | %0.00 | %0.00 | %0.00 |
| Temperature_and_Humidity | TCP | 150 | %0.00 | %0.00 | %0.00 | %0.00 |
| Temperature_and_Humidity | UDP | 229 | %0.00 | %0.00 | %0.00 | %0.00 |
| Water_Level | TCP | 1 | %0.00 | %0.00 | %100.00 | %0.00 |
| Water_Level | UDP | 13 | %0.00 | %0.00 | %100.00 | %0.00 |
| phValue | TCP | 589 | %0.00 | %0.00 | %100.00 | %0.00 |
| phValue | UDP | 707 | %0.00 | %0.00 | %100.00 | %0.00 |
| **TOPLAM** | TCP | 6,493 | %0.08 | %0.00 | %97.69 | %0.08 |
| **TOPLAM** | UDP | 2,492 | %38.44 | %0.00 | %85.23 | %38.44 |

## 2. Saldırı kayıtlarında profilde olmayan bağlantı payı (TCP = yakalama; UDP = çoğunlukla arka plan)

| Saldırı | Aile | Proto | Bağlantı | P1 | P2 | NEG | C80 (80 açık olsaydı) |
|---|---|---|---|---|---|---|---|
| Backdoor | MALWARE | TCP | 833 | %100.00 | %99.76 | %99.76 | %100.00 |
| Backdoor | MALWARE | UDP | 15 | %0.00 | %0.00 | %0.00 | %0.00 |
| DDoS_HTTP | DDOS | TCP | 12,114 | %100.00 | %99.99 | %100.00 | %0.01 |
| DDoS_HTTP | DDOS | UDP | 6 | %50.00 | %33.33 | %66.67 | %50.00 |
| DDoS_ICMP | DDOS | TCP | 0 | — | — | — | — |
| DDoS_ICMP | DDOS | UDP | 1 | %0.00 | %0.00 | %0.00 | %0.00 |
| DDoS_TCP | DDOS | TCP | 1,176,006 | %100.00 | %100.00 | %100.00 | %0.11 |
| DDoS_TCP | DDOS | UDP | 20 | %40.00 | %0.00 | %60.00 | %40.00 |
| DDoS_UDP | DDOS | TCP | 0 | — | — | — | — |
| DDoS_UDP | DDOS | UDP | 2,898,538 | %100.00 | %100.00 | %100.00 | %100.00 |
| MITM | SPOOFING | TCP | 0 | — | — | — | — |
| MITM | SPOOFING | UDP | 45 | %4.44 | %0.00 | %4.44 | %4.44 |
| Fingerprinting | RECON | TCP | 135 | %100.00 | %100.00 | %100.00 | %100.00 |
| Fingerprinting | RECON | UDP | 4 | %25.00 | %0.00 | %25.00 | %25.00 |
| Password | BRUTEFORCE | TCP | 14,116 | %100.00 | %100.00 | %100.00 | %0.00 |
| Password | BRUTEFORCE | UDP | 193 | %43.52 | %2.59 | %72.54 | %43.52 |
| Port_Scanning | RECON | TCP | 9,987 | %100.00 | %100.00 | %100.00 | %0.00 |
| Port_Scanning | RECON | UDP | 70 | %87.14 | %0.00 | %87.14 | %87.14 |
| Ransomware | MALWARE | TCP | 573 | %100.00 | %99.83 | %99.83 | %100.00 |
| Ransomware | MALWARE | UDP | 41 | %26.83 | %0.00 | %29.27 | %26.83 |
| SQL_injection | WEB | TCP | 4,383 | %100.00 | %100.00 | %100.00 | %0.00 |
| SQL_injection | WEB | UDP | 8 | %100.00 | %50.00 | %100.00 | %100.00 |
| Uploading | WEB | TCP | 7,580 | %100.00 | %100.00 | %100.00 | %74.87 |
| Uploading | WEB | UDP | 5 | %0.00 | %0.00 | %40.00 | %0.00 |
| Vulnerability_scanner | RECON | TCP | 2,609 | %100.00 | %99.69 | %100.00 | %0.31 |
| Vulnerability_scanner | RECON | UDP | 70 | %32.86 | %2.86 | %64.29 | %32.86 |
| XSS | WEB | TCP | 1,150 | %100.00 | %99.83 | %100.00 | %0.17 |
| XSS | WEB | UDP | 75 | %94.67 | %86.67 | %97.33 | %94.67 |

## 3. Modbus yeni cihaz (profil Modbus'suz)

- Modbus ikinci yarısı: TCP 5 bağlantının %100.00'i, UDP 264 bağlantının %3.03'i profilde değil.
- Diğer 9 kaydın yanlış alarmı (aynı profil): TCP %2.31.

## 4. Ölçütler

- K1_P1_tcp_false_alarm_le_1pct: False
- K2_NEG_ge_10x_and_10pct: True
- K3a_P1_tcp_catch_ge_95_all_families: True
- K3b_C80_web80_le_5pct: True
- K3c_C80_backdoor_ransomware_ge_95: True
- uploading_C80: 0.748681
- modbus_new_device_P1: 1.0

P1 profili (67 hizmet): tcp|146.101.60.86|443, tcp|192.168.0.128|1883, tcp|192.168.0.128|502, tcp|192.168.1.128|1883, tcp|192.168.2.116|1883, tcp|192.168.3.12|1883, tcp|192.168.4.30|1883, tcp|192.168.5.46|1883, tcp|192.168.5.46|5900, tcp|192.168.6.100|1883, tcp|192.168.7.55|1883, tcp|192.168.8.104|1883, udp|13.244.55.14|123, udp|143.107.229.210|123, udp|160.119.193.252|123, udp|160.119.216.197|123, udp|160.119.216.202|123, udp|160.119.216.206|123, udp|168.167.71.131|123, udp|172.105.75.114|123, udp|192.168.0.128|5900, udp|192.168.0.152|1025, udp|192.168.0.1|53, udp|192.168.0.255|137, udp|192.168.0.255|138, udp|192.168.1.255|137, udp|192.168.1.255|138, udp|192.168.2.1|53, udp|192.168.2.255|137, udp|192.168.2.255|138, udp|192.168.3.1|53, udp|192.168.3.255|137, udp|192.168.3.255|138, udp|192.168.4.1|53, udp|192.168.4.255|137, udp|192.168.4.255|138, udp|192.168.5.1|53, udp|192.168.5.255|138, udp|192.168.6.255|138, udp|192.168.7.1|53