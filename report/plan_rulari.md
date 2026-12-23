# Planificarea rulărilor, 27 dec. – 1 ian.

## Viteza mediului

Măsurată pe un laptop cu 4 nuclee, cu agentul random, inclusiv crearea hărților, normalizarea observațiilor și masca de acțiuni. Nu include antrenarea rețelei.

| Mediu | Trenuri | Pași/s |
|---|---|---|
| Nivel 1 cu un singur tren | 1 | 119 |
| Nivel 1 | 3 | 94 |
| Nivel 2 | 5 | 87 |
| Nivel 3 | 8 | 49 |
| Nivel 4 | 10 | 44 |

## Rulările persoanei D

Duratele sunt **limite inferioare**, calculate doar din viteza mediului. Durata reală se află din coloana `time_sec` din `metrics.csv`, după prima rulare cu DQN-ul real, iar tabelul se actualizează atunci.

| Ordine | Rulare | Rulări × pași | Minim per rulare | Minim total | Laptop | Pornire |
|---|---|---|---|---|---|---|
| 1 | Curriculum, DQN clasic | 1 × 450k | 1,3 h | 1,3 h | D | când e gata `train.py` |
| 2 | Curriculum, DQN îmbunătățit | 1 × 450k | 1,3 h | 1,3 h | D | după 1 |
| 3 | Ablation nivel 2, seed 0 | 4 × 200k | 0,6 h | 2,6 h | D | 27 dec. |
| 4 | Ablation nivel 2, seed 1 | 4 × 200k | 0,6 h | 2,6 h | de stabilit | 27 dec. |
| 5 | Ablation nivel 2, seed 2 | 4 × 200k | 0,6 h | 2,6 h | de stabilit | 27 dec. |
| 6 | Nivel 4, DQN îmbunătățit | 1 × 200k | 1,3 h | 1,3 h | D | cel târziu 30 dec. |

- Seed-urile de ablation se pot împărți pe laptopuri: `python experiments/ablation.py --seeds 1`. Folderele din `runs/nivel2` se copiază apoi la un loc.
- Dacă nu ajunge timpul, se renunță întâi la seed-ul 2, apoi la seed-ul 1. Bugetul de pași rămâne același la toate variantele, altfel comparația nu mai e corectă.
- Rulările finale pentru DQN (C) și A2C/PPO (B) se adaugă aici de fiecare, cu același buget de pași.
