# Cost per student per year: school-run filter server vs. commercial filters

Server capacity: **38.4 pages per second** - measured (stress test, 32 devices at once, p95 1.12s).

GPU: RTX 3070, undervolted, +200 MHz memory clock (see gpu_settings.txt of the stress test).

## Middle assumptions

| students | students_per_server | servers | hardware_usd | power_usd | staff_usd | total_usd | usd_per_student |
|---|---|---|---|---|---|---|---|
| 500 | 903.45 | 1 | 325.00 | 47.12 | 4000 | 4372.12 | 8.74 |
| 2000 | 903.45 | 3 | 975.00 | 141.37 | 4800 | 5916.37 | 2.96 |
| 10000 | 903.45 | 12 | 3900.00 | 565.49 | 8400 | 12865.49 | 1.29 |
| 40000 | 903.45 | 45 | 14625.00 | 2120.58 | 21600 | 38345.58 | 0.96 |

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
| pages_per_student_day | low | 100.00 | 2.19 | 1 |
| pages_per_student_day | high | 600.00 | 4.12 | 6 |
| school_day_hours | low | 6.00 | 2.95 | 3 |
| school_day_hours | high | 8.00 | 2.58 | 2 |
| peak_factor | low | 2.00 | 2.57 | 2 |
| peak_factor | high | 5.00 | 3.34 | 4 |
| target_utilisation | low | 0.50 | 3.34 | 4 |
| target_utilisation | high | 0.85 | 2.57 | 2 |
| server_cost_usd | low | 900.00 | 2.81 | 3 |
| server_cost_usd | high | 1800.00 | 3.15 | 3 |
| lifetime_years | low | 3.00 | 3.12 | 3 |
| lifetime_years | high | 5.00 | 2.86 | 3 |
| server_watts | low | 150.00 | 2.94 | 3 |
| server_watts | high | 300.00 | 2.98 | 3 |
| usd_per_kwh | low | 0.12 | 2.94 | 3 |
| usd_per_kwh | high | 0.25 | 2.99 | 3 |
| school_days | low | 175.00 | 2.96 | 3 |
| school_days | high | 185.00 | 2.96 | 3 |
| staff_hours_per_year | low | 20.00 | 1.46 | 3 |
| staff_hours_per_year | high | 200.00 | 5.96 | 3 |
| staff_hours_per_extra_server | low | 2.00 | 2.66 | 3 |
| staff_hours_per_extra_server | high | 20.00 | 3.56 | 3 |
| staff_usd_per_hour | low | 35.00 | 2.24 | 3 |
| staff_usd_per_hour | high | 75.00 | 4.16 | 3 |

## If the server were slower or faster (2,000 students)

| capacity_pages_per_s | capacity_factor | students_per_server | usd_per_student |
|---|---|---|---|
| 9.60 | 0.25 | 225.86 | 5.27 |
| 19.21 | 0.50 | 451.72 | 3.73 |
| 38.41 | 1.00 | 903.45 | 2.96 |
| 76.82 | 2.00 | 1806.90 | 2.57 |
| 153.65 | 4.00 | 3613.80 | 2.19 |

## All assumptions favourable / unfavourable at once

| case | students | students_per_server | servers | hardware_usd | power_usd | staff_usd | total_usd | usd_per_student |
|---|---|---|---|---|---|---|---|---|
| all assumptions favourable | 500 | 4701.63 | 1 | 180.00 | 25.20 | 700 | 905.20 | 1.81 |
| all assumptions favourable | 2000 | 4701.63 | 1 | 180.00 | 25.20 | 700 | 905.20 | 0.45 |
| all assumptions favourable | 10000 | 4701.63 | 3 | 540.00 | 75.60 | 840 | 1455.60 | 0.15 |
| all assumptions favourable | 40000 | 4701.63 | 9 | 1620.00 | 226.80 | 1260 | 3106.80 | 0.08 |
| middle | 500 | 903.45 | 1 | 325.00 | 47.12 | 4000 | 4372.12 | 8.74 |
| middle | 2000 | 903.45 | 3 | 975.00 | 141.37 | 4800 | 5916.37 | 2.96 |
| middle | 10000 | 903.45 | 12 | 3900.00 | 565.49 | 8400 | 12865.49 | 1.29 |
| middle | 40000 | 903.45 | 45 | 14625.00 | 2120.58 | 21600 | 38345.58 | 0.96 |
| all assumptions unfavourable | 500 | 138.28 | 4 | 2400.00 | 333.00 | 19500 | 22233.00 | 44.47 |
| all assumptions unfavourable | 2000 | 138.28 | 15 | 9000.00 | 1248.75 | 36000 | 46248.75 | 23.12 |
| all assumptions unfavourable | 10000 | 138.28 | 73 | 43800.00 | 6077.25 | 123000 | 172877.25 | 17.29 |
| all assumptions unfavourable | 40000 | 138.28 | 290 | 174000.00 | 24142.50 | 448500 | 646642.50 | 16.17 |

## Published vendor prices (filter only, per student per year)

| product | usd_per_student_year | source |
|---|---|---|
| Securly Filter Premium (REMC SAVE cooperative bid, 1-4,999 students) | 3.70 | https://remcsave.org/catalog/view/item/48179 |
| Securly Filter Premium (REMC SAVE, 40,000+ students) | 2.18 | https://remcsave.org/catalog/view/item/48179 |
| Securly (Oswego 308, IL, board document, 15,400 students) | 3.30 | https://go.boarddocs.com/il/oswego308/Board.nsf/files/CZLJ894AF237/$file/Securly%20Classroom%20Update.pdf |
| GoGuardian Admin (reseller price list 2024, 1-1,499 seats) | 7.50 | https://www.clearwinds.net/wp-content/uploads/2024/02/Price-List-GoGuardian.pdf |
| GoGuardian Admin (reseller price list 2024, 40,000+ seats) | 3.25 | https://www.clearwinds.net/wp-content/uploads/2024/02/Price-List-GoGuardian.pdf |

Not included on either side: the school network itself, counselling time for danger reports, devices, and vendor features outside filtering (classroom screen view, parent apps). Vendor prices are list or cooperative-contract prices; districts negotiate their own.
