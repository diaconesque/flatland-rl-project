# Flatland RL: compararea unor agenți value-based și policy-based

> Textele marcate **[de completat – X]** aparțin persoanei X sau depind de rezultate care nu există încă.

## 1. Introducere

Proiectul compară patru agenți de reinforcement learning care conduc trenuri în mediul Flatland: DQN clasic, DQN îmbunătățit (Double, Dueling, PER, n-step), A2C și PPO. Toți folosesc o politică partajată între trenuri. Ca repere avem un agent random și euristica „cel mai scurt drum”.

Întrebările la care răspunde raportul:

1. Cât aduce fiecare extensie față de algoritmul de bază din familia ei?
2. Cum se compară cele două familii la același buget de pași de simulare?
3. Ce se întâmplă când crește numărul de trenuri și apar defecțiuni?

## 2. Mediul Flatland

### 2.1 Problema de re-planificare

Într-o rețea feroviară, mai multe trenuri împart aceeași infrastructură și fiecare are o destinație și un orar. Planul inițial este valabil doar cât timp totul merge conform orarului. Când un tren se defectează, el blochează linia, iar trenurile din spate și cele care vin din sens opus trebuie să primească alte rute sau alte momente de plecare. Aceasta este problema de re-planificare a vehiculelor (*Vehicle Re-scheduling Problem*, VRSP).

Problema este dificilă din trei motive:

- **Deciziile sunt cuplate.** Ruta cea mai scurtă pentru un tren poate bloca alte trenuri. Numărul de combinații de acțiuni crește exponențial cu numărul de trenuri.
- **Unele greșeli nu se pot repara.** Trenurile nu merg cu spatele. Două trenuri care se întâlnesc față în față pe o linie simplă rămân blocate până la finalul episodului (*deadlock*).
- **Planul trebuie refăcut repede.** O soluție optimă calculată de la zero după fiecare defecțiune poate dura prea mult.

Flatland a fost creat pentru a studia această problemă cu metode de RL și de cercetări operaționale [1, 2]. O politică învățată este interesantă aici pentru că ia decizia următoare direct din observație, fără să recalculeze tot planul.

### 2.2 Flatland ca proces de decizie

Folosim `flatland-rl` 4.3.0. Harta este o grilă în care fiecare celulă conține un tip de șină, iar o celulă poate fi ocupată de un singur tren.

- **Agenți:** fiecare tren are o poziție, o direcție, o viteză, o destinație și un interval de timp în care trebuie să plece și să ajungă.
- **Acțiuni:** `DO_NOTHING` (0), `MOVE_LEFT` (1), `MOVE_FORWARD` (2), `MOVE_RIGHT` (3), `STOP_MOVING` (4). Șina limitează direcțiile posibile, așa că folosim o mască de acțiuni valide.
- **Când se decide:** mediul semnalează prin `action_required` momentele în care acțiunea contează: când trenul este gata de plecare sau când este pe hartă și urmează să iasă din celula curentă. Trenurile mai lente stau mai mulți pași într-o celulă, deci iau decizii mai rar.
- **Observația:** `TreeObsForRailEnv` cu adâncime 2, adică un arbore cu 1 + 4 + 16 = 21 de noduri. Fiecare nod are 12 valori, deci vectorul final are 252 de valori.
- **Finalul episodului:** toate trenurile au ajuns sau s-a atins numărul maxim de pași, calculat de mediu din lungimea drumurilor și din viteza trenurilor.

**Recompensa este rară.** În versiunea 4.3.0, cu setările implicite, trenul nu primește −1 la fiecare pas. Primește o singură valoare, la sosire sau la finalul episodului:

| Situație | Recompensă |
|---|---|
| A ajuns la timp | 0 |
| A ajuns târziu | −(întârzierea, în pași) |
| Nu a plecat deloc | −(durata drumului cel mai scurt) |
| E pe hartă, dar nu a ajuns | −(întârzierea estimată la destinație) |

Agentul află deci foarte târziu dacă o decizie a fost bună. De aici vin două alegeri pe care le verificăm prin ablation: reward shaping și n-step returns.

### 2.3 Niveluri, seed-uri și metrici

Nivelurile sunt definite în `envs/make_env.py`:

| Nivel | Hartă | Trenuri | Rata defecțiunilor | Viteze |
|---|---|---|---|---|
| 1 | 25 × 25 | 3 | 0 | 1 |
| 2 | 30 × 30 | 5 | 1/300 | 1; 0,5 |
| 3 | 40 × 40 | 8 | 1/200 | 1; 0,5; 0,33 |
| 4 | 50 × 50 | 10 | 1/100 | 1; 0,5; 0,33; 0,25 |

**[de completat – A: descrierea metricilor și a seed-urilor de test]**

## 3. Metode

### 3.1 Observații și recompense
**[de completat – B]**

### 3.2 DQN clasic și DQN îmbunătățit
**[de completat – C]**

### 3.3 A2C și PPO
**[de completat – B]**

## 4. Experimente

### 4.1 Reproductibilitate

Fiecare rulare are propriul folder cu trei lucruri: `config.json` (nivel, seed, hiperparametri), `metrics.csv` (o linie pe episod) și log-urile TensorBoard. Antrenarea, validarea și testarea folosesc hărți diferite: seed-urile de antrenare încep de la 1 000 000, cele de validare sunt 500 000–500 029, iar cele de test sunt 10 000–10 199. În log se scrie recompensa brută din mediu, ca rulările cu și fără shaping să poată fi comparate.

### 4.2 Curriculum

Antrenarea are trei etape: 1 tren (100k pași), 3 trenuri (150k) și 5 trenuri (200k). Fiecare etapă pornește de la modelul celei anterioare. Nivelurile din config încep cu 3 trenuri, așa că prima etapă folosește harta nivelului 1 cu un singur tren. După fiecare etapă, agentul este evaluat fără explorare pe 30 de hărți de validare. Prima etapă este trecută doar cu cel puțin 80% sosiri.

Pragul este realist: pe aceleași 30 de hărți cu un tren, euristica ajunge la destinație în 100% din cazuri, iar agentul random în 33%.

### 4.3 Ablation

Pornim de la DQN-ul îmbunătățit și scoatem câte o singură componentă, pe nivelul 2 (5 trenuri), cu trei seed-uri și același buget de pași:

| Variantă | PER | n-step | Reward shaping |
|---|---|---|---|
| `dqn_imbunatatit` | da | 3 | da |
| `fara_per` | nu (uniform) | 3 | da |
| `fara_nstep` | da | 1 | da |
| `fara_shaping` | da | 3 | nu |

Variantele se compară după procentul de sosiri și cel de deadlock, nu după recompensa modificată, care are altă scară când shaping-ul este oprit.

## 5. Rezultate

### 5.1 Agenții de referință

![Agenții de referință pe cele patru niveluri](figuri/results.png)

| Nivel | Random: sosiri | Random: deadlock | Cel mai scurt drum: sosiri | Cel mai scurt drum: deadlock |
|---|---|---|---|---|
| 1 | 16,0% | 40% | 54,7% | 48% |
| 2 | 8,8% | 90% | 48,0% | 64% |
| 3 | 12,5% | 86% | 38,8% | 66% |
| 4 | 5,4% | 100% | 23,8% | 78% |

*50 de hărți de test pe nivel, din `results.json`. „Deadlock” este procentul de episoade care se termină cu cel puțin un tren blocat.*

Euristica duce la destinație de 3 până la 5 ori mai multe trenuri decât agentul random, dar scade de la 54,7% la 23,8% pe măsură ce nivelul crește. Limita ei este coordonarea: cu un singur tren ajunge mereu, iar cu trei trenuri aproape jumătate din episoade se termină cu un deadlock. Fiecare tren verifică doar celula următoare, deci nu vede un tren care vine din sens opus pe aceeași linie. Aici ar trebui să câștige un agent RL, pentru că observația arborescentă conține și conflictele de mai departe.

Pe nivelul 1, euristica are mai multe episoade cu deadlock decât agentul random (48% față de 40%). O explicație posibilă este că trenurile agentului random înaintează mai puțin și se întâlnesc mai rar; nu am verificat-o separat.

| Random, nivel 1 | Cel mai scurt drum, nivel 1 | Cel mai scurt drum, nivel 2 (deadlock) |
|---|---|---|
| ![](figuri/random_nivel1.gif) | ![](figuri/shortest_nivel1.gif) | ![](figuri/shortest_nivel2_deadlock.gif) |

*Primele două GIF-uri folosesc aceeași hartă (seed 500003), aleasă pentru că arată clar diferența; nu este un episod mediu.*

### 5.2 Curbe de învățare
**[de completat – D, după rulările cu DQN]**

### 5.3 Comparația finală a agenților
**[de completat – A și D]**

### 5.4 Ablation
**[de completat – D, după rulările cu DQN]**

### 5.5 Nivelul 4
**[de completat – D, după rulările cu DQN]**

## 6. Concluzii
**[de completat – toți]**

## Bibliografie

1. S. Mohanty et al., *Flatland-RL: Multi-Agent Reinforcement Learning on Trains*, arXiv:2012.05893, 2020.
2. F. Laurent et al., *Flatland Competition 2020: MAPF and MARL for Efficient Train Coordination on a Grid World*, PMLR 133, 2021.
