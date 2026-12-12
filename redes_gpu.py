"""N-HiTS y N-BEATS (globales y por grupo DTW) para la sección 7.6 de experimento_global.ipynb.

No se ejecuta desde el notebook: necesita PyTorch y neuralforecast, que no están en requirements.txt
(son pesados y no hacen falta para nada más). Para reproducir:

    python -m venv venv_redes
    venv_redes/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128   # o .../whl/cpu
    venv_redes/bin/pip install neuralforecast pyarrow
    venv_redes/bin/python redes_gpu.py          # desde la carpeta "Parcial Final"

Guarda los pronósticos en resultados_exploracion/ (el notebook los lee de ahí).
Con una GPU RTX 5070 tarda unos 25 minutos; en CPU, varias horas.
"""
import logging
import warnings
from pathlib import Path

import pandas as pd
import torch
from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATS, NHITS

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
torch.set_float32_matmul_precision("medium")

H = 4
CACHE = Path("resultados_exploracion")
grupos = pd.read_csv("grupos_dtw.csv", index_col="municipio")["grupo"]
datos = pd.concat({m: pd.read_csv(Path("series") / f"{m}.csv", parse_dates=["fecha"]).set_index("fecha")["tmax"]
                   for m in grupos.index}, names=["unique_id", "ds"]).rename("y").reset_index()
# Configuración base: en la exploración se probaron 6 variantes de N-HiTS (entrada 52/104, con o sin dummies de mes,
# red pequeña, tasa de aprendizaje); la mejor en el año de validación fue esta misma
COMUN = dict(h=H, input_size=104, scaler_type="standard", max_steps=1000, val_check_steps=100,
             early_stop_patience_steps=3, random_seed=2026, enable_progress_bar=False, logger=False)


def evaluar(d, nombre):
    """13 bloques de 4 semanas, reentrenando en cada origen; las 52 semanas previas sirven para la parada temprana."""
    nf = NeuralForecast(models=[{"NHITS": NHITS, "NBEATS": NBEATS}[nombre](**COMUN)], freq="W-SUN")
    r = nf.cross_validation(d, n_windows=13, step_size=H, refit=True, val_size=52)
    return r.reset_index(drop=True).rename(columns={nombre: "pronostico"})


for nombre in ["NHITS", "NBEATS"]:
    pd.concat([evaluar(datos, nombre)]).to_parquet(CACHE / f"{nombre.lower()}_global.parquet")
    pd.concat([evaluar(datos[datos["unique_id"].isin(m.index)], nombre)
               for _, m in grupos.groupby(grupos)]).to_parquet(CACHE / f"{nombre.lower()}_dtw.parquet")
    print(nombre, "listo")
