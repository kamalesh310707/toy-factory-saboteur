# Grinch Physical & Replay Stress-Test Log

Offline baseline measured on CPU (DINOv2-S, ottle 10-shot calibration) + synthetic guardrails. Append live camera trials below on demo day.

| object | condition | verdict | S | T_img | c | f_anom | excluded_glare_% | notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| bottle | normal | INTRUSION | 0.1331 | 0.2439 | 0.984 | 0.00 | 21.2% | Offline replay baseline |
| bottle | small_defect (broken_small) | INTRUSION | 0.3249 | 0.2439 | 0.964 | 0.02 | 20.4% | Offline replay baseline |
| bottle | big_defect (broken_large) | INTRUSION | 0.4068 | 0.2439 | 0.798 | 0.18 | 20.9% | Offline replay baseline |
| hazelnut | swapped_object (OOD) | INTRUSION | 0.6549 | 0.2439 | 0.160 | 0.97 | 0.0% | Offline replay baseline |
| mat | empty_mat (NO OBJECT) | NO OBJECT | 0.5399 | 0.2439 | 0.118 | 0.99 | 0.0% | Offline replay baseline |
| mat | hand_border (INTRUSION) | INTRUSION | 0.6044 | 0.2439 | 0.133 | 0.89 | 0.0% | Offline replay baseline |
| bottle | flashlight_saturated (GLARE) | NO OBJECT | 0.0000 | 0.2439 | 0.086 | 0.00 | 100.0% | Offline replay baseline |
