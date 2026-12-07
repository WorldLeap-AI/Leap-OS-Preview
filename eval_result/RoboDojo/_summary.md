# RoboDojo Evaluation Summary

## Overview (by capability dimension)

Progress † marks incomplete evaluation (126 = 42 tasks × 3 seeds). Cells show `mean ±std` across seeds; scores reflect completed cells only. Policies are sorted by overall Avg SR.

| Policy | Progress | Generalization SR (%) | Generalization Score | Precision SR (%) | Precision Score | Long-Horizon SR (%) | Long-Horizon Score | Memory SR (%) | Memory Score | Open SR (%) | Open Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Leap_OS_Preview (arx_x5) | 99.2% † (125/126) | 79.83 ±1.52 | 84.30 ±1.59 | 93.42 ±1.01 | 94.36 ±0.85 | 78.08 ±1.90 | 89.39 ±1.13 | 94.56 ±0.68 | 95.04 ±0.72 | 84.92 ±1.05 | 91.06 ±0.25 | 86.16 ±0.77 | 90.83 ±0.70 |

## Generalization: Standard vs Random (25 episodes each)

Each cell shows `mean ±std` across seeds, averaged over the 12 Generalization tasks with completed data for that half. Δ = Random − Standard (mean SR). Sorted by Standard SR.

| Policy | Standard SR (%) | Standard Score | Random SR (%) | Random Score | Δ SR | Δ Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leap_OS_Preview (arx_x5) | 84.33 ±1.78 | 87.92 ±1.69 | 75.33 ±2.60 | 80.68 ±2.29 | -9.00 | -7.24 |

### Per-task Standard vs Random

Additional view only: each of the 12 Generalization tasks is listed as the 25-episode standard split and its `_random` sibling. Columns match the per-policy all-task tables. Existing merged 50-episode scores are unchanged.

#### Leap_OS_Preview (arx_x5)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>stack_bowls</nobr> | 96 | 96.60 | 100 | 100.00 | 100 | 100.00 | 99 ±2 | 98.87 ±1.70 |
| <nobr>stack_bowls_random</nobr> | 92 | 92.60 | 80 | 83.00 | 92 | 92.60 | 88 ±6 | 89.40 ±4.80 |
| <nobr>push_T</nobr> | 92 | 92.00 | 92 | 92.00 | 92 | 92.00 | 92 ±0 | 92.00 ±0.00 |
| <nobr>push_T_random</nobr> | 84 | 84.00 | 100 | 100.00 | 96 | 96.00 | 93 ±8 | 93.33 ±8.00 |
| <nobr>pack_objects_into_box</nobr> | 64 | 80.40 | 56 | 73.00 | 52 | 65.00 | 57 ±6 | 72.80 ±7.70 |
| <nobr>pack_objects_into_box_random</nobr> | 28 | 55.20 | 28 | 49.80 | 40 | 61.80 | 32 ±6 | 55.60 ±6.00 |
| <nobr>fold_clothes</nobr> | 96 | 96.00 | 96 | 96.80 | 92 | 93.60 | 95 ±2 | 95.47 ±1.60 |
| <nobr>fold_clothes_random</nobr> | 84 | 87.20 | 88 | 89.60 | 80 | 84.00 | 84 ±4 | 86.93 ±2.80 |
| <nobr>hang_mugs</nobr> | 72 | 83.20 | 88 | 91.80 | 96 | 97.60 | 85 ±12 | 90.87 ±7.20 |
| <nobr>hang_mugs_random</nobr> | 68 | 79.80 | 76 | 84.60 | 40 | 61.00 | 61 ±18 | 75.13 ±11.80 |
| <nobr>sweep_blocks</nobr> | 44 | 44.00 | 64 | 64.00 | 40 | 40.00 | 49 ±12 | 49.33 ±12.00 |
| <nobr>sweep_blocks_random</nobr> | 48 | 48.00 | 36 | 36.00 | 40 | 40.00 | 41 ±6 | 41.33 ±6.00 |
| <nobr>pour_liquid_into_cup</nobr> | 96 | 96.00 | 100 | 100.00 | 100 | 100.00 | 99 ±2 | 98.67 ±2.00 |
| <nobr>pour_liquid_into_cup_random</nobr> | 100 | 100.00 | 100 | 100.00 | 92 | 92.00 | 97 ±4 | 97.33 ±4.00 |
| <nobr>make_toast</nobr> | 68 | 81.00 | 68 | 82.00 | 68 | 80.00 | 68 ±0 | 81.00 ±1.00 |
| <nobr>make_toast_random</nobr> | 88 | 90.00 | 80 | 86.00 | 68 | 73.00 | 79 ±10 | 83.00 ±8.50 |
| <nobr>arrange_largest_number</nobr> | 100 | 100.00 | 100 | 100.00 | 100 | 100.00 | 100 ±0 | 100.00 ±0.00 |
| <nobr>arrange_largest_number_random</nobr> | 84 | 87.60 | 96 | 97.20 | 88 | 91.00 | 89 ±6 | 91.93 ±4.80 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 84 | 84.00 | 92 | 92.00 | 96 | 96.00 | 91 ±6 | 90.67 ±6.00 |
| <nobr>sort_nesting_dolls_by_size_random</nobr> | 92 | 92.00 | 92 | 92.00 | 68 | 68.00 | 84 ±12 | 84.00 ±12.00 |
| <nobr>store_laptop_and_headphones</nobr> | 72 | 80.00 | 80 | 90.40 | 80 | 85.60 | 77 ±4 | 85.33 ±5.20 |
| <nobr>store_laptop_and_headphones_random</nobr> | 60 | 72.00 | 56 | 75.20 | 64 | 76.80 | 60 ±4 | 74.67 ±2.40 |
| <nobr>stack_blocks</nobr> | 100 | 100.00 | 100 | 100.00 | 100 | 100.00 | 100 ±0 | 100.00 ±0.00 |
| <nobr>stack_blocks_random</nobr> | 96 | 96.60 | 96 | 96.60 | 92 | 93.20 | 95 ±2 | 95.47 ±1.70 |
| **Avg Standard** | 82.0 | 86.10 | 86.3 | 90.17 | 84.7 | 87.48 | 84 ±2 | 87.92 ±2.03 |
| **Avg Random** | 77.0 | 82.08 | 77.3 | 82.50 | 71.7 | 77.45 | 75 ±3 | 80.68 ±2.52 |

## Leap_OS_Preview (arx_x5)

| Task | Seed 0 SR (%) | Seed 0 Score | Seed 1 SR (%) | Seed 1 Score | Seed 2 SR (%) | Seed 2 Score | Avg SR (%) | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <nobr>align_blocks</nobr> | 98 | 98.00 | 98 | 98.00 | 98 | 98.00 | 98 ±0 | 98.00 ±0.00 |
| <nobr>arrange_largest_number</nobr> | 92 | 93.80 | 98 | 98.60 | 94 | 95.50 | 95 ±3 | 95.97 ±2.40 |
| <nobr>build_tower</nobr> | 100 | 100.00 | 98 | 98.00 | 98 | 98.00 | 99 ±1 | 98.67 ±1.00 |
| <nobr>classify_objects</nobr> | 88 | 92.80 | 90 | 92.50 | 98 | 98.80 | 92 ±5 | 94.70 ±3.15 |
| <nobr>classify_objects_by_language</nobr> | 90 | 93.40 | 82 | 87.40 | 86 | 90.40 | 86 ±4 | 90.40 ±3.00 |
| <nobr>cover_blocks</nobr> | 100 | 100.00 | 100 | 100.00 | 100 | 100.00 | 100 ±0 | 100.00 ±0.00 |
| <nobr>deposit_coin</nobr> | 90 | 92.00 | 88 | 90.00 | 82 | 85.60 | 87 ±4 | 89.20 ±3.20 |
| <nobr>fasten_screws</nobr> | 92 | 96.00 | 96 | 98.00 | 92 | 96.00 | 93 ±2 | 96.67 ±1.00 |
| <nobr>fill_egg_holder</nobr> | 82 | 93.60 | 74 | 85.20 | 72 | 85.60 | 76 ±5 | 88.13 ±4.20 |
| <nobr>fill_pen_holder</nobr> | 66 | 82.40 |  |  | 48 | 72.60 |  |  |
| <nobr>fold_clothes</nobr> | 90 | 91.60 | 92 | 93.20 | 86 | 88.80 | 89 ±3 | 91.20 ±2.20 |
| <nobr>general_pickup</nobr> | 88 | 88.00 | 88 | 88.00 | 86 | 86.00 | 87 ±1 | 87.33 ±1.00 |
| <nobr>hang_mugs</nobr> | 70 | 81.50 | 82 | 88.20 | 68 | 79.30 | 73 ±7 | 83.00 ±4.45 |
| <nobr>imitate_sorting_sequence</nobr> | 80 | 82.50 | 86 | 89.00 | 82 | 85.30 | 83 ±3 | 85.60 ±3.25 |
| <nobr>insert_key</nobr> | 92 | 93.20 | 92 | 93.20 | 88 | 89.80 | 91 ±2 | 92.07 ±1.70 |
| <nobr>insert_tubes</nobr> | 100 | 100.00 | 98 | 98.80 | 100 | 100.00 | 99 ±1 | 99.60 ±0.60 |
| <nobr>make_kong</nobr> | 94 | 94.00 | 94 | 94.00 | 94 | 94.00 | 94 ±0 | 94.00 ±0.00 |
| <nobr>make_toast</nobr> | 78 | 85.50 | 74 | 84.00 | 68 | 76.50 | 73 ±5 | 82.00 ±4.50 |
| <nobr>match_and_pick_from_conveyor</nobr> | 86 | 86.00 | 94 | 94.00 | 92 | 92.00 | 91 ±4 | 90.67 ±4.00 |
| <nobr>organize_table</nobr> | 20 | 69.50 | 26 | 73.50 | 26 | 71.50 | 24 ±3 | 71.50 ±2.00 |
| <nobr>pack_objects_into_box</nobr> | 46 | 67.80 | 42 | 61.40 | 46 | 63.40 | 45 ±2 | 64.20 ±3.20 |
| <nobr>pick_from_conveyor_by_image</nobr> | 84 | 84.00 | 88 | 88.00 | 82 | 82.00 | 85 ±3 | 84.67 ±3.00 |
| <nobr>play_Xylophone</nobr> | 96 | 96.00 | 92 | 92.00 | 90 | 90.00 | 93 ±3 | 92.67 ±3.00 |
| <nobr>play_stacking_toy</nobr> | 90 | 95.40 | 90 | 95.00 | 84 | 91.60 | 88 ±3 | 94.00 ±1.90 |
| <nobr>play_tic_tac_toe</nobr> | 100 | 100.00 | 100 | 100.00 | 100 | 100.00 | 100 ±0 | 100.00 ±0.00 |
| <nobr>plug_in_charger</nobr> | 100 | 100.00 | 100 | 100.00 | 94 | 94.00 | 98 ±3 | 98.00 ±3.00 |
| <nobr>pour_balls_into_vase</nobr> | 84 | 84.00 | 88 | 88.00 | 92 | 92.00 | 88 ±4 | 88.00 ±4.00 |
| <nobr>pour_by_language</nobr> | 100 | 100.00 | 98 | 98.00 | 100 | 100.00 | 99 ±1 | 99.33 ±1.00 |
| <nobr>pour_liquid_into_cup</nobr> | 98 | 98.00 | 100 | 100.00 | 96 | 96.00 | 98 ±2 | 98.00 ±2.00 |
| <nobr>press_by_number</nobr> | 100 | 100.00 | 100 | 100.00 | 100 | 100.00 | 100 ±0 | 100.00 ±0.00 |
| <nobr>push_T</nobr> | 88 | 88.00 | 96 | 96.00 | 94 | 94.00 | 93 ±4 | 92.67 ±4.00 |
| <nobr>put_bottles_into_dustbin</nobr> | 90 | 94.00 | 86 | 91.00 | 82 | 88.30 | 86 ±4 | 91.10 ±2.85 |
| <nobr>solve_equation</nobr> | 92 | 92.00 | 92 | 92.00 | 96 | 96.00 | 93 ±2 | 93.33 ±2.00 |
| <nobr>sort_nesting_dolls_by_size</nobr> | 88 | 88.00 | 92 | 92.00 | 82 | 82.00 | 87 ±5 | 87.33 ±5.00 |
| <nobr>stack_blocks</nobr> | 98 | 98.30 | 98 | 98.30 | 96 | 96.60 | 97 ±1 | 97.73 ±0.85 |
| <nobr>stack_blocks_by_language</nobr> | 98 | 98.40 | 98 | 98.40 | 96 | 96.40 | 97 ±1 | 97.73 ±1.00 |
| <nobr>stack_bowls</nobr> | 94 | 94.60 | 90 | 91.50 | 96 | 96.30 | 93 ±3 | 94.13 ±2.40 |
| <nobr>store_laptop_and_headphones</nobr> | 66 | 76.00 | 68 | 82.80 | 72 | 81.20 | 69 ±3 | 80.00 ±3.40 |
| <nobr>store_tools_in_toolbox</nobr> | 38 | 77.50 | 24 | 77.50 | 38 | 78.00 | 33 ±7 | 77.67 ±0.25 |
| <nobr>swap_T</nobr> | 100 | 100.00 | 100 | 100.00 | 98 | 98.00 | 99 ±1 | 99.33 ±1.00 |
| <nobr>swap_blocks</nobr> | 96 | 96.00 | 92 | 92.00 | 96 | 96.00 | 95 ±2 | 94.67 ±2.00 |
| <nobr>sweep_blocks</nobr> | 46 | 46.00 | 50 | 50.00 | 40 | 40.00 | 45 ±5 | 45.33 ±5.00 |
| **Avg (per seed)** | 85.4 | 90.19 | 86.2 | 90.91 | 84.0 | 88.94 | 85 ±1 | 90.01 ±0.99 |

