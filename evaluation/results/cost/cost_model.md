# Cost per student per year: school-run filter server vs. commercial filters

Server capacity: **140.7 pages per second** - ESTIMATED from batched scoring (1.2 ms per item) and the reviewer (0.12s per piece, 0% of pieces reviewed); replace with the stress test.

GPU: RTX 3070, undervolted, +200 MHz memory clock (see gpu_settings.txt of the stress test).

## How much the LLM review costs (2,000 students, middle assumptions)

| setup | pages_per_s | students_per_server | servers | usd_per_student |
|---|---|---|---|---|
| text model only (no LLM review) | 140.74 | 3310.11 | 1 | 2.19 |
| LLM reviews 10% of pieces (ordinary browsing) | 15.48 | 364.06 | 6 | 4.12 |
| LLM reviews 25% of pieces | 6.63 | 155.91 | 13 | 6.82 |
| LLM reviews 50% of pieces (balanced test set) | 3.39 | 79.84 | 26 | 11.84 |

## Middle assumptions

| students | students_per_server | servers | hardware_usd | power_usd | staff_usd | total_usd | usd_per_student |
|---|---|---|---|---|---|---|---|
| 500 | 3310.11 | 1 | 325.00 | 47.12 | 4000 | 4372.12 | 8.74 |
| 2000 | 3310.11 | 1 | 325.00 | 47.12 | 4000 | 4372.12 | 2.19 |
| 10000 | 3310.11 | 4 | 1300.00 | 188.50 | 5200 | 6688.50 | 0.67 |
| 40000 | 3310.11 | 13 | 4225.00 | 612.61 | 8800 | 13637.61 | 0.34 |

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
| pages_per_student_day | high | 600.00 | 2.57 | 2 |
| school_day_hours | low | 6.00 | 2.18 | 1 |
| school_day_hours | high | 8.00 | 2.19 | 1 |
| peak_factor | low | 2.00 | 2.19 | 1 |
| peak_factor | high | 5.00 | 2.57 | 2 |
| target_utilisation | low | 0.50 | 2.19 | 1 |
| target_utilisation | high | 0.85 | 2.19 | 1 |
| server_cost_usd | low | 900.00 | 2.14 | 1 |
| server_cost_usd | high | 1800.00 | 2.25 | 1 |
| lifetime_years | low | 3.00 | 2.24 | 1 |
| lifetime_years | high | 5.00 | 2.15 | 1 |
| server_watts | low | 150.00 | 2.18 | 1 |
| server_watts | high | 300.00 | 2.19 | 1 |
| usd_per_kwh | low | 0.12 | 2.18 | 1 |
| usd_per_kwh | high | 0.25 | 2.20 | 1 |
| school_days | low | 175.00 | 2.19 | 1 |
| school_days | high | 185.00 | 2.19 | 1 |
| staff_hours_per_year | low | 20.00 | 0.69 | 1 |
| staff_hours_per_year | high | 200.00 | 5.19 | 1 |
| staff_hours_per_extra_server | low | 2.00 | 2.19 | 1 |
| staff_hours_per_extra_server | high | 20.00 | 2.19 | 1 |
| staff_usd_per_hour | low | 35.00 | 1.59 | 1 |
| staff_usd_per_hour | high | 75.00 | 3.19 | 1 |

## If the server were slower or faster (2,000 students)

| capacity_pages_per_s | capacity_factor | students_per_server | usd_per_student |
|---|---|---|---|
| 35.18 | 0.25 | 827.53 | 2.96 |
| 70.37 | 0.50 | 1655.06 | 2.57 |
| 140.74 | 1.00 | 3310.11 | 2.19 |
| 281.47 | 2.00 | 6620.22 | 2.19 |
| 562.94 | 4.00 | 13240.44 | 2.19 |

## All assumptions favourable / unfavourable at once

| case | students | students_per_server | servers | hardware_usd | power_usd | staff_usd | total_usd | usd_per_student |
|---|---|---|---|---|---|---|---|---|
| all assumptions favourable | 500 | 17226.09 | 1 | 180.00 | 25.20 | 700 | 905.20 | 1.81 |
| all assumptions favourable | 2000 | 17226.09 | 1 | 180.00 | 25.20 | 700 | 905.20 | 0.45 |
| all assumptions favourable | 10000 | 17226.09 | 1 | 180.00 | 25.20 | 700 | 905.20 | 0.09 |
| all assumptions favourable | 40000 | 17226.09 | 3 | 540.00 | 75.60 | 840 | 1455.60 | 0.04 |
| middle | 500 | 3310.11 | 1 | 325.00 | 47.12 | 4000 | 4372.12 | 8.74 |
| middle | 2000 | 3310.11 | 1 | 325.00 | 47.12 | 4000 | 4372.12 | 2.19 |
| middle | 10000 | 3310.11 | 4 | 1300.00 | 188.50 | 5200 | 6688.50 | 0.67 |
| middle | 40000 | 3310.11 | 13 | 4225.00 | 612.61 | 8800 | 13637.61 | 0.34 |
| all assumptions unfavourable | 500 | 506.65 | 1 | 600.00 | 83.25 | 15000 | 15683.25 | 31.37 |
| all assumptions unfavourable | 2000 | 506.65 | 4 | 2400.00 | 333.00 | 19500 | 22233.00 | 11.12 |
| all assumptions unfavourable | 10000 | 506.65 | 20 | 12000.00 | 1665.00 | 43500 | 57165.00 | 5.72 |
| all assumptions unfavourable | 40000 | 506.65 | 79 | 47400.00 | 6576.75 | 132000 | 185976.75 | 4.65 |

## Published vendor prices (filter only, per student per year)

| product | usd_per_student_year | source |
|---|---|---|
| Securly Filter Premium (REMC SAVE cooperative bid, 1-4,999 students) | 3.70 | https://remcsave.org/catalog/view/item/48179 |
| Securly Filter Premium (REMC SAVE, 40,000+ students) | 2.18 | https://remcsave.org/catalog/view/item/48179 |
| Securly (Oswego 308, IL, board document, 15,400 students) | 3.30 | https://go.boarddocs.com/il/oswego308/Board.nsf/files/CZLJ894AF237/$file/Securly%20Classroom%20Update.pdf |
| GoGuardian Admin (reseller price list 2024, 1-1,499 seats) | 7.50 | https://www.clearwinds.net/wp-content/uploads/2024/02/Price-List-GoGuardian.pdf |
| GoGuardian Admin (reseller price list 2024, 40,000+ seats) | 3.25 | https://www.clearwinds.net/wp-content/uploads/2024/02/Price-List-GoGuardian.pdf |

Not included on either side: the school network itself, counselling time for danger reports, devices, and vendor features outside filtering (classroom screen view, parent apps). Vendor prices are list or cooperative-contract prices; districts negotiate their own.
