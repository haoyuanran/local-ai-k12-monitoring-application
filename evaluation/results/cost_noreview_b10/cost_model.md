# Cost per student per year: school-run filter server vs. commercial filters

Server capacity: **59.0 pages per second** - measured (stress test, 32 devices at once, p95 0.97s).

GPU: RTX 3070, undervolted, +200 MHz memory clock (see gpu_settings.txt of the stress test).

## Middle assumptions

| students | students_per_server | servers | hardware_usd | power_usd | staff_usd | total_usd | usd_per_student |
|---|---|---|---|---|---|---|---|
| 500 | 1387.95 | 1 | 325.00 | 47.12 | 4000 | 4372.12 | 8.74 |
| 2000 | 1387.95 | 2 | 650.00 | 94.25 | 4400 | 5144.25 | 2.57 |
| 10000 | 1387.95 | 8 | 2600.00 | 376.99 | 6800 | 9776.99 | 0.98 |
| 40000 | 1387.95 | 29 | 9425.00 | 1366.60 | 15200 | 25991.60 | 0.65 |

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
| pages_per_student_day | high | 600.00 | 3.34 | 4 |
| school_day_hours | low | 6.00 | 2.57 | 2 |
| school_day_hours | high | 8.00 | 2.58 | 2 |
| peak_factor | low | 2.00 | 2.19 | 1 |
| peak_factor | high | 5.00 | 2.96 | 3 |
| target_utilisation | low | 0.50 | 2.96 | 3 |
| target_utilisation | high | 0.85 | 2.57 | 2 |
| server_cost_usd | low | 900.00 | 2.47 | 2 |
| server_cost_usd | high | 1800.00 | 2.70 | 2 |
| lifetime_years | low | 3.00 | 2.68 | 2 |
| lifetime_years | high | 5.00 | 2.51 | 2 |
| server_watts | low | 150.00 | 2.56 | 2 |
| server_watts | high | 300.00 | 2.59 | 2 |
| usd_per_kwh | low | 0.12 | 2.56 | 2 |
| usd_per_kwh | high | 0.25 | 2.59 | 2 |
| school_days | low | 175.00 | 2.57 | 2 |
| school_days | high | 185.00 | 2.57 | 2 |
| staff_hours_per_year | low | 20.00 | 1.07 | 2 |
| staff_hours_per_year | high | 200.00 | 5.57 | 2 |
| staff_hours_per_extra_server | low | 2.00 | 2.42 | 2 |
| staff_hours_per_extra_server | high | 20.00 | 2.87 | 2 |
| staff_usd_per_hour | low | 35.00 | 1.91 | 2 |
| staff_usd_per_hour | high | 75.00 | 3.67 | 2 |

## If the server were slower or faster (2,000 students)

| capacity_pages_per_s | capacity_factor | students_per_server | usd_per_student |
|---|---|---|---|
| 14.75 | 0.25 | 346.99 | 4.12 |
| 29.51 | 0.50 | 693.98 | 2.96 |
| 59.01 | 1.00 | 1387.95 | 2.57 |
| 118.02 | 2.00 | 2775.90 | 2.19 |
| 236.05 | 4.00 | 5551.81 | 2.19 |

## All assumptions favourable / unfavourable at once

| case | students | students_per_server | servers | hardware_usd | power_usd | staff_usd | total_usd | usd_per_student |
|---|---|---|---|---|---|---|---|---|
| all assumptions favourable | 500 | 7223.01 | 1 | 180.00 | 25.20 | 700 | 905.20 | 1.81 |
| all assumptions favourable | 2000 | 7223.01 | 1 | 180.00 | 25.20 | 700 | 905.20 | 0.45 |
| all assumptions favourable | 10000 | 7223.01 | 2 | 360.00 | 50.40 | 770 | 1180.40 | 0.12 |
| all assumptions favourable | 40000 | 7223.01 | 6 | 1080.00 | 151.20 | 1050 | 2281.20 | 0.06 |
| middle | 500 | 1387.95 | 1 | 325.00 | 47.12 | 4000 | 4372.12 | 8.74 |
| middle | 2000 | 1387.95 | 2 | 650.00 | 94.25 | 4400 | 5144.25 | 2.57 |
| middle | 10000 | 1387.95 | 8 | 2600.00 | 376.99 | 6800 | 9776.99 | 0.98 |
| middle | 40000 | 1387.95 | 29 | 9425.00 | 1366.60 | 15200 | 25991.60 | 0.65 |
| all assumptions unfavourable | 500 | 212.44 | 3 | 1800.00 | 249.75 | 18000 | 20049.75 | 40.10 |
| all assumptions unfavourable | 2000 | 212.44 | 10 | 6000.00 | 832.50 | 28500 | 35332.50 | 17.67 |
| all assumptions unfavourable | 10000 | 212.44 | 48 | 28800.00 | 3996.00 | 85500 | 118296.00 | 11.83 |
| all assumptions unfavourable | 40000 | 212.44 | 189 | 113400.00 | 15734.25 | 297000 | 426134.25 | 10.65 |

## Published vendor prices (filter only, per student per year)

| product | usd_per_student_year | source |
|---|---|---|
| Securly Filter Premium (REMC SAVE cooperative bid, 1-4,999 students) | 3.70 | https://remcsave.org/catalog/view/item/48179 |
| Securly Filter Premium (REMC SAVE, 40,000+ students) | 2.18 | https://remcsave.org/catalog/view/item/48179 |
| Securly (Oswego 308, IL, board document, 15,400 students) | 3.30 | https://go.boarddocs.com/il/oswego308/Board.nsf/files/CZLJ894AF237/$file/Securly%20Classroom%20Update.pdf |
| GoGuardian Admin (reseller price list 2024, 1-1,499 seats) | 7.50 | https://www.clearwinds.net/wp-content/uploads/2024/02/Price-List-GoGuardian.pdf |
| GoGuardian Admin (reseller price list 2024, 40,000+ seats) | 3.25 | https://www.clearwinds.net/wp-content/uploads/2024/02/Price-List-GoGuardian.pdf |

Not included on either side: the school network itself, counselling time for danger reports, devices, and vendor features outside filtering (classroom screen view, parent apps). Vendor prices are list or cooperative-contract prices; districts negotiate their own.
