# Cost per student per year: school-run filter server vs. commercial filters

Server capacity: **27.5 pages per second** - measured (stress test, 32 devices at once, p95 1.25s).

GPU: RTX 3070, undervolted, +200 MHz memory clock (see gpu_settings.txt of the stress test).

## Middle assumptions

| students | students_per_server | servers | hardware_usd | power_usd | staff_usd | total_usd | usd_per_student |
|---|---|---|---|---|---|---|---|
| 500 | 647.66 | 1 | 325.00 | 47.12 | 4000 | 4372.12 | 8.74 |
| 2000 | 647.66 | 4 | 1300.00 | 188.50 | 5200 | 6688.50 | 3.34 |
| 10000 | 647.66 | 16 | 5200.00 | 753.98 | 10000 | 15953.98 | 1.60 |
| 40000 | 647.66 | 62 | 20150.00 | 2921.69 | 28400 | 51471.69 | 1.29 |

## Assumptions (low / middle / high)

| assumption | low | middle | high |
|---|---|---|---|
| pages_per_student_day | 100.00 | 250.00 | 600.00 |
| school_day_hours | 6.00 | 7.00 | 8.00 |
| peak_factor | 2.00 | 3.00 | 5.00 |
| target_utilisation | 0.50 | 0.70 | 0.85 |
| server_cost_usd | 900.00 | 1300.00 | 1800.00 |
| lifetime_years | 3.00 | 4.00 | 5.00 |
| server_watts | 150.00 | 220.00 | 300.00 |
| usd_per_kwh | 0.12 | 0.17 | 0.25 |
| school_days | 175.00 | 180.00 | 185.00 |
| staff_hours_per_year | 20.00 | 80.00 | 200.00 |
| staff_hours_per_extra_server | 2.00 | 8.00 | 20.00 |
| staff_usd_per_hour | 35.00 | 50.00 | 75.00 |

## Sensitivity (2,000 students; one assumption at a time)

| assumption | case | value | usd_per_student | servers |
|---|---|---|---|---|
| pages_per_student_day | low | 100.00 | 2.57 | 2 |
| pages_per_student_day | high | 600.00 | 4.89 | 8 |
| school_day_hours | low | 6.00 | 3.33 | 4 |
| school_day_hours | high | 8.00 | 2.97 | 3 |
| peak_factor | low | 2.00 | 2.96 | 3 |
| peak_factor | high | 5.00 | 4.12 | 6 |
| target_utilisation | low | 0.50 | 3.73 | 5 |
| target_utilisation | high | 0.85 | 2.96 | 3 |
| server_cost_usd | low | 900.00 | 3.14 | 4 |
| server_cost_usd | high | 1800.00 | 3.59 | 4 |
| lifetime_years | low | 3.00 | 3.56 | 4 |
| lifetime_years | high | 5.00 | 3.21 | 4 |
| server_watts | low | 150.00 | 3.31 | 4 |
| server_watts | high | 300.00 | 3.38 | 4 |
| usd_per_kwh | low | 0.12 | 3.32 | 4 |
| usd_per_kwh | high | 0.25 | 3.39 | 4 |
| school_days | low | 175.00 | 3.34 | 4 |
| school_days | high | 185.00 | 3.35 | 4 |
| staff_hours_per_year | low | 20.00 | 1.84 | 4 |
| staff_hours_per_year | high | 200.00 | 6.34 | 4 |
| staff_hours_per_extra_server | low | 2.00 | 2.89 | 4 |
| staff_hours_per_extra_server | high | 20.00 | 4.24 | 4 |
| staff_usd_per_hour | low | 35.00 | 2.56 | 4 |
| staff_usd_per_hour | high | 75.00 | 4.64 | 4 |

## If the server were slower or faster (2,000 students)

| capacity_pages_per_s | capacity_factor | students_per_server | usd_per_student |
|---|---|---|---|
| 6.88 | 0.25 | 161.91 | 6.82 |
| 13.77 | 0.50 | 323.83 | 4.50 |
| 27.54 | 1.00 | 647.66 | 3.34 |
| 55.07 | 2.00 | 1295.31 | 2.57 |
| 110.15 | 4.00 | 2590.63 | 2.19 |

## All assumptions favourable / unfavourable at once

| case | students | students_per_server | servers | hardware_usd | power_usd | staff_usd | total_usd | usd_per_student |
|---|---|---|---|---|---|---|---|---|
| all assumptions favourable | 500 | 3370.46 | 1 | 180.00 | 25.20 | 700 | 905.20 | 1.81 |
| all assumptions favourable | 2000 | 3370.46 | 1 | 180.00 | 25.20 | 700 | 905.20 | 0.45 |
| all assumptions favourable | 10000 | 3370.46 | 3 | 540.00 | 75.60 | 840 | 1455.60 | 0.15 |
| all assumptions favourable | 40000 | 3370.46 | 12 | 2160.00 | 302.40 | 1470 | 3932.40 | 0.10 |
| middle | 500 | 647.66 | 1 | 325.00 | 47.12 | 4000 | 4372.12 | 8.74 |
| middle | 2000 | 647.66 | 4 | 1300.00 | 188.50 | 5200 | 6688.50 | 3.34 |
| middle | 10000 | 647.66 | 16 | 5200.00 | 753.98 | 10000 | 15953.98 | 1.60 |
| middle | 40000 | 647.66 | 62 | 20150.00 | 2921.69 | 28400 | 51471.69 | 1.29 |
| all assumptions unfavourable | 500 | 99.13 | 6 | 3600.00 | 499.50 | 22500 | 26599.50 | 53.20 |
| all assumptions unfavourable | 2000 | 99.13 | 21 | 12600.00 | 1748.25 | 45000 | 59348.25 | 29.67 |
| all assumptions unfavourable | 10000 | 99.13 | 101 | 60600.00 | 8408.25 | 165000 | 234008.25 | 23.40 |
| all assumptions unfavourable | 40000 | 99.13 | 404 | 242400.00 | 33633.00 | 619500 | 895533.00 | 22.39 |

## Published vendor prices (filter only, per student per year)

| product | usd_per_student_year | source |
|---|---|---|
| Securly Filter Premium (REMC SAVE cooperative bid, 1-4,999 students) | 3.70 | https://remcsave.org/catalog/view/item/48179 |
| Securly Filter Premium (REMC SAVE, 40,000+ students) | 2.18 | https://remcsave.org/catalog/view/item/48179 |
| Securly (Oswego 308, IL, board document, 15,400 students) | 3.30 | https://go.boarddocs.com/il/oswego308/Board.nsf/files/CZLJ894AF237/$file/Securly%20Classroom%20Update.pdf |
| GoGuardian Admin (reseller price list 2024, 1-1,499 seats) | 7.50 | https://www.clearwinds.net/wp-content/uploads/2024/02/Price-List-GoGuardian.pdf |
| GoGuardian Admin (reseller price list 2024, 40,000+ seats) | 3.25 | https://www.clearwinds.net/wp-content/uploads/2024/02/Price-List-GoGuardian.pdf |

Not included on either side: the school network itself, counselling time for danger reports, devices, and vendor features outside filtering (classroom screen view, parent apps). Vendor prices are list or cooperative-contract prices; districts negotiate their own.
