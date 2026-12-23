# Flatland RL: compararea unor agenți value-based și policy-based

>de completat --> inseamna ca trb completat de alte pers sau nu am inca datele

## 1. Introducere

Proiectul compara patru agenti de reinforcement learning care conduc trenuri in mediul Flatland: DQN clasic, Double DQN, Dueling DQN, PER, n-step, A2C și PPO. 

Pasi in problema:

1. Cum se imbunateste algoritmul de baza in functie de complexitatea adusa (adica DQN vs DQN imbunatatit)
2. Care algoritm raspunde cel mai bine pt acest mediu
3. Ce se intampla cand creste nr de trenuri si/sau de defectiuni 

## 2. Mediul Flatland

### 2.1 HOW IT WORKS

Mediul ne ofera un circuit feroviar pe care il putem personaliza, adaugandu-i sine, trenuri, probabilitatea de defectiune, gari, totul pentru a testa agentul in functie de obstacole. Fiecare tren ar trebui sa ia cea mai scurta ruta pentru a ajunge in gara-destinatie, dar pe drum exista o probabilitate (data de noi) ca trenul sa se defecteze si sa ramana un timp asa. Astfel, celelalte trenuri trebuie sa se reorienteze spre alte sine libere, fara sa se blocheze. De asemenea, trenurile nu pot merge din directii opuse pe aceeasi linie.

Probleme care apar:

- **Deciziile sunt dependente unele de altele.** Ruta unui tren depinde de ruta celorlalte trenuri, si deci cel mai scurt drum pentru un tren poate bloca un altul.
 
- **Deadlock** Daca doua trenuri se intalnesc fata in fata pe aceeasi linie, nu se mai poate face nimic

- **Informatiile sunt partiale**Trenurile nu vad toata harta (desi env are aceasta optiune, dar pt o harta complexa si un nr ridicat de trenuri, ar fi prea multa informatie), deci deciziile trebuie luate local si rapid


### 2.2 Decizii

Folosim `flatland-rl` 4.3.0.

- **Agenti:** fiecare tren are o pozitie, o directie, o viteza, o destinatie si un interval de timp in care trebuie sa parcurga traseul
- **Actiuni:** `DO_NOTHING` (0), `MOVE_LEFT` (1), `MOVE_FORWARD` (2), `MOVE_RIGHT` (3), `STOP_MOVING` (4). Fun fact, mediul e facut astfel incat daca agentul la inceput alege miscari imposibile (ex: sina merge inainte, dar el alege stanga), sa iterpreteze asta ca dorinta de a se misca si deci ia decizia posibila de miscare
- **Cand se decide:** avem parametrul de `action_required`, care ne transmite atunci cand este necesara o decizie (trenul are unde sa inainteze, sa schimbe directiile etc)
- **Informatia** `TreeObsForRailEnv` (teoretic mediul are si GlobalObsForRailEnv, dar nu il folosim pentru ca e prea mult)cu adancime n
- **Finalul episodului:** toate trenurile au ajuns sau s-a atins numarul maxim de pasi

**Recompensa este sparse.** In versiunea 4.3.0, cu setarile implicite, trenul nu primeste −1 la fiecare pas. Primeste o singura valoare, la sosire sau la finalul episodului:

| Situatie | Reward |
|---|---|
| A ajuns la timp | 0 |
| A ajuns tarziu | −(întarzierea, în pași) |
| Nu a plecat deloc | −(durata drumului cel mai scurt) |
|Nu a ajuns | −(intarzierea la destinatie) |

Agentul afla foarte tarziu daca o decizie a fost buna. Deci putem verifica reward shaping si n-step returns prin ablation (= se da la o parte fiecare element pe rand, ca sa se compare diferentele)

### 2.3 Configurarea noastra

Se regaseste in `envs/make_env.py`:

| Nivel | Harta | Trenuri | Rata defectiunilor | Viteze |
|---|---|---|---|---|
| 1 | 25 × 25 | 3 | 0 | 1 |
| 2 | 30 × 30 | 5 | 1/300 | 1; 0,5 |
| 3 | 40 × 40 | 8 | 1/200 | 1; 0,5; 0,33 |
| 4 | 50 × 50 | 10 | 1/100 | 1; 0,5; 0,33; 0,25 |

**[de completat – eva: descrierea metricilor si a seed-urilor de test]**

## 3. Metode

### 3.1 Observatii si recompense
**[de completat – ale]**

### 3.2 DQN clasic si DQN îmbunatatit
**[de completat – iulia]**

### 3.3 A2C si PPO
**[de completat – ale]**

## 4. Experimente

### 4.1 Reproductibilitate

Fiecare rulare are propriul folder cu trei lucruri: `config.json` (nivel, seed, hiperparametri), `metrics.csv` (o linie pe episod) si log-urile TensorBoard. Antrenarea, validarea si testarea folosesc harti diferite (impiedicam overfitting): seed-urile de antrenare incep de la 1 000 000, cele de validare sunt 500 000–500 029, iar cele de test sunt 10 000–10 199. in log se scrie recompensa bruta din mediu, ca rularile cu si fara shaping sa fie compareate corect.

### 4.2 Pasi

Antrenarea are trei etape: 1 tren (100k pasi), 3 trenuri (150k) si 5 trenuri (200k).  Nivelurile din config incep cu 3 trenuri, dar am inceput si cu un tren ca sa vedem cum e. Dupa fiecare etapa, agentul este evaluat fara explorare pe 30 de harti de validare. Prima etapa este trecuta doar cu cel putin 80% sosiri.


### 4.3 Ablation

Pornim de la DQN-ul îmbunătățit și scoatem câte o singură componentă, pe nivelul 2 (5 trenuri), cu trei seed-uri și același buget de pași:

| Varianta | PER | n-step | Reward shaping |
|---|---|---|---|
| `dqn_imbunatatit` | da | 3 | da |
| `fara_per` | nu (uniform) | 3 | da |
| `fara_nstep` | da | 1 | da |
| `fara_shaping` | da | 3 | nu |

Variantele se compara dupa procentul de sosiri si cel de deadlock

## 5. Rezultate

### 5.1 Bottom-level agents 

![Agentii de baza cu care vom compara (random si shortest-path heuristic)](figuri/results.png)

| Nivel | Random: sosiri | Random: deadlock | Cel mai scurt drum: sosiri | Cel mai scurt drum: deadlock |
|---|---|---|---|---|
| 1 | 16,0% | 40% | 54,7% | 48% |
| 2 | 8,8% | 90% | 48,0% | 64% |
| 3 | 12,5% | 86% | 38,8% | 66% |
| 4 | 5,4% | 100% | 23,8% | 78% |

 

Euristica duce la mult mai multe trenuri decat agentul random, dar scade de la 54,7% la 23,8% pe masura ce complexitatea mediului creste.Pentru ca tot ce poate face este sa aleaga cel mai scurt drum, nu tine cont de restul trenurilor: cu un singur tren ajunge mereu, iar cu trei trenuri aproape jumatate din episoade se termina cu un deadlock. de aceea avem nevoie de un agent care poate invata.


### 5.2 Curbe de invatare
**[de completat – eu, dupa rularile cu DQN]**

### 5.3 Comparatia finala a agentilor
**[de completat – eu si/sau eva]**

### 5.4 Ablation
**[de completat – me again, dupa DQN]**

### 5.5 Nivelul 4
**[de completat – eu, dupa dqn]**

## 6. Concluzii
**[de completat – all?]**

## Bibliografie

-- site-ul cu flatland din curs si github repo-ul 
