# Experimente

Logging, curriculum, ablation, grafice și GIF-uri. Comenzile se rulează din rădăcina repo-ului.

## Ce conține

| Fișier | Rol |
|---|---|
| `configs.py` | hiperparametrii din plan, variantele de DQN, etapele de curriculum, seed-urile |
| `logger.py` | `RunLogger`: `config.json`, `metrics.csv` și log-uri TensorBoard pentru fiecare rulare |
| `common.py` | antrenare + evaluare pentru o rulare; legătura cu `train.py` |
| `curriculum.py` | 1 tren → 3 trenuri → 5 trenuri, fiecare etapă pornește de la modelul anterior |
| `ablation.py` | PER vs. uniform, n = 3 vs. n = 1, cu vs. fără shaping; tot de aici se rulează nivelul 4 |
| `plots.py` | curba de învățare, graficul de ablation, comparația agenților |
| `make_gifs.py` | GIF cu un episod |
| `stub_train.py` | agent aleator care ține locul lui `train.py` la verificarea scripturilor |

## Ce trebuie să ofere `train.py` (persoana C)

```python
def train(cfg, logger, init_model=None):    # -> calea modelului salvat
def load_agent(path, cfg):                  # -> agent cu act(obs, mask, eps)
```

- `cfg` vine din `make_config(...)`: hiperparametri, flag-uri (`double`, `dueling`, `per`, `n_step`), `env`, `reward`, `seed` și `total_steps` (bugetul în pași de simulare).
- Hărțile de antrenare se creează cu `train_env_seed(cfg["seed"], episode)`, ca să nu se suprapună cu seed-urile de test.
- La final de episod se apelează `logger.log_episode(...)`, cu recompensa **brută**, fără shaping.
- Modelul se salvează în `logger.run_dir`.

`stub_train.py` arată forma acestor funcții, dar alege acțiuni aleatoare și nu învață. În `train.py`, o tranziție merge de la o decizie a trenului la următoarea (`action_required`), iar recompensele dintre ele se adună.

## Comenzi

```bash
python experiments/test_experiments.py                  # testele (sau: ... curriculum / ablation, separat)

python experiments/curriculum.py --variant dqn_clasic --seed 0
python experiments/ablation.py --seeds 0 1 2            # nivelul 2 (5 trenuri)
python experiments/ablation.py --level 4 --variants dqn_imbunatatit --seeds 0

python experiments/plots.py results                     # din results.json
python experiments/plots.py learning runs/curriculum/dqn_clasic_s0/1_1_tren runs/curriculum/dqn_clasic_s0/2_3_trenuri
python experiments/plots.py ablation runs/nivel2

python experiments/make_gifs.py --agent random --seed 500003
python experiments/make_gifs.py --agent model --model runs/.../model.keras --seed 500003

tensorboard --logdir runs
```

Cu `--stub`, `curriculum.py` și `ablation.py` merg și fără `train.py`. Rezultatele ajung în `runs_stub/`, iar graficele sunt marcate cu „STUB”. Nu se folosesc în raport.

O rulare de ablation deja evaluată este sărită la repornire. Una întreruptă trebuie ștearsă manual din `runs/`.
