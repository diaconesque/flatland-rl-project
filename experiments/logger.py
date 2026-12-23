import csv
import json
import os
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"    # fara mesajele de info de la TensorFlow
import tensorflow as tf


class RunLogger:
    # o rulare = un folder cu:
    #   config.json - nivel, seed, hiperparametri
    #   metrics.csv - o linie pe episod (din el se fac graficele)
    #   tb/         - log-urile TensorBoard

    def __init__(self, run_dir, config):
        self.run_dir = Path(run_dir)
        if (self.run_dir / "metrics.csv").exists():
            raise FileExistsError(f"Exista deja o rulare in {self.run_dir}")
        self.run_dir.mkdir(parents=True, exist_ok=True)

        with open(self.run_dir / "config.json", "w") as f:
            json.dump(config, f, indent=4)

        self.file = open(self.run_dir / "metrics.csv", "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["episode", "env_steps", "arrival_rate", "reward", "deadlock", "epsilon", "loss", "time_sec"])

        self.writer = tf.summary.create_file_writer(str(self.run_dir / "tb"))
        self.start = time.time()

    def log_episode(self, episode, env_steps, arrival_rate, reward, deadlock, epsilon=None, loss=None):
        # reward = recompensa din mediu, fara shaping
        time_sec = round(time.time() - self.start, 1)
        self.csv.writerow([episode, env_steps, arrival_rate, reward, int(deadlock), epsilon, loss, time_sec])
        self.file.flush()   # salvam imediat, ca sa nu pierdem datele daca se opreste rularea

        with self.writer.as_default():
            tf.summary.scalar("arrival_rate", arrival_rate, step=env_steps)
            tf.summary.scalar("reward", reward, step=env_steps)
            tf.summary.scalar("deadlock", int(deadlock), step=env_steps)
            if epsilon is not None:
                tf.summary.scalar("epsilon", epsilon, step=env_steps)
            if loss is not None:
                tf.summary.scalar("loss", loss, step=env_steps)

    def close(self):
        self.file.close()
        self.writer.close()
