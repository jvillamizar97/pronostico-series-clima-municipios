# Pronóstico semanal de temperatura máxima en municipios de Colombia

Pronóstico a **4 semanas** de la temperatura máxima semanal (`tmax`) con series de tiempo:
primero para un municipio (**Andalucía, Valle del Cauca**) comparando los modelos clásicos, y luego para
**960 municipios** con modelos globales de machine learning.

Parcial final de **Aprendizaje Automático III – Series de tiempo** (Maestría en IA).

## Resultados

**1. Andalucía (`parcial_andalucia.ipynb`)**
- Datos: 850 semanas (2010–2026) sin vacíos; ciclo anual marcado y memoria de corto plazo.
- Protocolo: ventana expansiva, 13 bloques de 4 semanas; se elige en validación y se mide en prueba.
- Modelo elegido: **ETS(A,N,A)**, RMSE **0.58 °C**, 13 % menos error que el ingenuo.
- Pronóstico: ~27.0 °C (IC 95 %: 25.8–28.3 °C). Empata estadísticamente con Prophet y la regresión
  (prueba de Diebold-Mariano).

**2. Agrupamiento DTW (`bono_clustering.ipynb`)**: agrupa los municipios por la forma de su ciclo anual
de `tmax` (Dynamic Time Warping).

**3. Experimento global (`experimento_global.ipynb`)**: ¿modelo local, global por grupo o global único?
- El global por grupo DTW (LightGBM) y la regresión lineal local superan al ETS; mezclar todos los municipios empeora.
- Modelo final: promedio de regresión local directa y LightGBM por grupo DTW con corrección de sesgo
  adaptativa: **MASE 0.787, RMSE 0.539 °C, mejor que el ETS en el 96 % de los municipios**.
- Lección: las variables (memoria + ciclo anual) pesan más que el algoritmo.

## Contenido

| Ruta | Qué hay |
|---|---|
| `parcial_andalucia.ipynb` | Auditoría, EDA (STL, ADF/KPSS, ACF/PACF), protocolo de evaluación, promedio móvil, ETS, regresión, ARIMA/SARIMA, Prophet y selección |
| `bono_clustering.ipynb` | Agrupamiento de municipios con DTW (`grupos_dtw.csv`) |
| `experimento_global.ipynb` | Modelos globales con LightGBM/`mlforecast`, Optuna y controles |
| `*.py` + `*.html` | Scripts de análisis complementarios y sus reportes interactivos |
| `redes_gpu.py` | N-HiTS y N-BEATS (se corrió aparte, con GPU) |
| `series/` | Series semanales por municipio (`fecha, tmax, tmin, hrelativa`) |
| `datos_externos/` | Índice ONI (El Niño) de NOAA |
| `resultados_exploracion/` | Caché en parquet de los experimentos, para no reentrenar todo |

## Datos

- Clima: **AgERA5** (reanálisis ERA5 corregido en superficie, Copernicus Climate Change Service), agregado semanal.
- ONI: NOAA Climate Prediction Center.

## Reproducir

```
pip install -r requirements.txt   # probado con Python 3.12
```
Ejecutar los notebooks desde la raíz del repositorio. Semillas fijas (Optuna) y versiones fijadas en `requirements.txt`.
