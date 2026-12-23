import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

FIELDS = ["episode", "env_steps", "arrival_rate", "reward", "deadlock", "epsilon", "loss", "time_sec"]


class RunLogger:
    # o rulare = un folder cu:
    #   config.json  - nivel, seed, hiperparametri
    #   metrics.csv  - o linie pe episod (din el se fac graficele)
    #   tb/          - log-urile TensorBoard

    def __init__(self, run_dir, config):
        self.run_dir = Path(run_dir)
        if (self.run_dir / "metrics.csv").exists():
            raise FileExistsError(f"Exista deja o rulare in {self.run_dir}; sterge-o sau alege alt nume")
        self.run_dir.mkdir(parents=True, exist_ok=True)

        with open(self.run_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)

        self.file = open(self.run_dir / "metrics.csv", "w", newline="", encoding="utf-8")
        self.csv = csv.DictWriter(self.file, fieldnames=FIELDS)
        self.csv.writeheader()
        self.writer = tf.summary.create_file_writer(str(self.run_dir / "tb"))
        self.start = time.time()

    def log_episode(self, episode, env_steps, arrival_rate, reward, deadlock, epsilon=None, loss=None):
        # reward = suma recompenselor BRUTE din mediu (fara shaping),
        # altfel rularile cu si fara shaping nu se pot compara
        row = {
            "episode": episode, "env_steps": env_steps, "arrival_rate": float(arrival_rate),
            "reward": float(reward), "deadlock": int(deadlock),
            "epsilon": epsilon, "loss": None if loss is None else float(loss),
            "time_sec": round(time.time() - self.start, 1),
        }
        self.csv.writerow(row)
        self.file.flush()   # daca rularea cade, ramane tot ce s-a scris pana atunci

        with self.writer.as_default():
            for key in ("arrival_rate", "reward", "deadlock", "epsilon", "loss"):
                if row[key] is not None:
                    tf.summary.scalar(key, row[key], step=env_steps)

    def close(self):
        self.file.close()
        self.writer.close()
