# Pronóstico semanal de la temperatura máxima en municipios de Colombia

Pronóstico a **4 semanas** de la temperatura máxima semanal (`tmax`, datos AgERA5 2010–2026) con series de tiempo, en
tres niveles:

1. **Un municipio (Andalucía, Valle del Cauca):** comparación de métodos estadísticos clásicos bajo un mismo protocolo
   de evaluación, guiada por el análisis exploratorio y el análisis de residuos.
2. **960 municipios:** agrupamiento por la forma del ciclo anual con *Dynamic Time Warping* (DTW).
3. **Extensión:** ¿conviene un modelo por municipio, uno por grupo climático o uno solo para todo el país?
   (regresión con rezagos frente a LightGBM, local / por grupo / global).

Proyecto final de *Aprendizaje Automático III – Series de tiempo* (Maestría en Inteligencia Artificial Aplicada).
Informe completo: [`informe/informe.pdf`](informe/informe.pdf) (8 páginas).

---

## Resultados en una mirada

| Pregunta | Respuesta |
|---|---|
| ¿Qué explica la serie? | Un **ciclo anual aditivo** y una **memoria de corto plazo** de varias semanas; sin tendencia lineal aprovechable. |
| ¿Qué modelo se eligió? | **Regresión dinámica AR(7) + 11 dummies de mes**: menor RMSE de validación (0.579 °C); en prueba, RMSE 0.586 °C (13 % menos que el ingenuo), menor MASE (0.868), sesgo casi nulo y residuos de ruido blanco. |
| ¿Qué se pronostica? | ~**27.0 °C** del 19 de abril al 10 de mayo de 2026 (IC 95 %: 25.9–28.1 °C), entre 0.3 y 0.5 °C sobre la climatología del mes. |
| ¿Hay regímenes climáticos? | Sí: **3 grupos** de ciclo anual con coherencia territorial (sin usar coordenadas). Andalucía pertenece al grupo 2. |
| ¿Uno, pocos o muchos modelos? | **3 modelos LightGBM por grupo DTW** (MASE 0.851) empatan en la práctica con **960 regresiones locales** (0.845); un solo modelo para todo el país es peor (0.879–0.897). |
| ¿Qué aprendí? | **Las variables pesan más que el algoritmo**: con la misma información (rezagos + ciclo), una regresión lineal local le gana a LightGBM local. |

<p align="center">
  <img src="docs/img/prueba.png" width="85%" alt="Año de prueba: observado frente a los modelos finalistas"><br>
  <em>Año de prueba (13 bloques de 4 semanas): regresión dinámica AR(7) + dummies frente a ETS y la regresión con dummies.</em>
</p>

---

## Metodología

**Protocolo de evaluación.** Ventana expansiva: en cada origen el modelo se reentrena con toda la historia y pronostica
4 semanas; el origen avanza 4 semanas sin solapamiento. Dos años completos (13 bloques cada uno):

- **Validación** (abr-2024 a abr-2025): se eligen la configuración de cada familia y el modelo final (criterio: RMSE).
- **Prueba** (abr-2025 a abr-2026): solo confirma. Como en validación compiten decenas de configuraciones, el error del
  ganador es optimista; un año que no participa en ninguna decisión lo mide sin sesgo.

**Métricas.** RMSE (castiga los errores grandes, los más costosos ante extremos térmicos), MASE (error relativo al
ingenuo; sin escala, permite comparar municipios) y sesgo.

**Del diagnóstico al modelo.**

| Paso | Hallazgo | Decisión |
|---|---|---|
| EDA (STL, ADF/KPSS, ACF/PACF) | Ciclo anual fuerte ($F_S$ = 0.69), tendencia débil que oscila con El Niño, serie estacionaria | Incluir el ciclo, no extrapolar una recta, $d = 0$ |
| Seis familias en validación | El ciclo mejora a todas; la tendencia no mejora a ninguna | Mejor de cada familia a la ronda final |
| Residuos de cada modelo | Prophet y la regresión con dummies capturan el ciclo pero dejan memoria (ACF₁ ≈ 0.5) | Añadir rezagos a la regresión con dummies |
| PACF de esos residuos + AIC/BIC | Memoria significativa hasta el rezago 7–8 | AR(p) + dummies, p = 1…8 en validación → **p = 7** |
| Selección final | Menor RMSE de validación y residuos de ruido blanco | **AR(7) + dummies de mes** |

Familias comparadas: líneas base (ingenuo, ingenuo estacional), promedio móvil, suavización exponencial (SES, Holt,
Holt-Winters, ETS), regresión lineal (tendencia, dummies), ARIMA (AutoARIMA, SARIMA, búsqueda bayesiana con Optuna,
ARIMAX) y Prophet (por defecto y calibrado con Optuna).

<p align="center">
  <img src="docs/img/pronostico.png" width="75%" alt="Pronóstico a 4 semanas"><br>
  <em>Últimos dos años y pronóstico a 4 semanas con intervalo de 95 %.</em>
</p>

---

## Agrupamiento con DTW

Cada municipio se resume en su **perfil anual** (temperatura media de cada semana del año, sin el año de prueba) y se
normaliza para comparar la *forma* del ciclo y no su nivel. *k*-medias con distancia DTW (banda de Sakoe-Chiba de 4
semanas); el codo y la silueta coinciden en **k = 3** (silueta 0.52).

| Grupo | Municipios | Ciclo anual | Ejemplos |
|---|---|---|---|
| 1 | 357 | Máximo a inicio de año, mínimo en noviembre | Montería, Valledupar |
| 2 | 333 | Máximo en agosto–septiembre, mínimo en noviembre | Medellín, Neiva, **Andalucía** |
| 3 | 270 | Máximo en febrero, mínimo en julio | Villavicencio, Leticia |

<p align="center">
  <img src="docs/img/grupos.png" width="80%" alt="Forma del ciclo anual de cada grupo DTW">
</p>

## Extensión: ¿uno, pocos o muchos modelos?

Misma especificación para los 960 municipios, respaldada por un EDA agregado por grupo: rezagos 1–4 (memoria), rezago
52 y mes (ciclo anual). Dos algoritmos con la misma información, en tres alcances, frente al ETS(A,N,A) local:

| MASE (año de prueba) | Un modelo por municipio (960) | Uno por grupo DTW (3) | Uno para todos (1) |
|---|---|---|---|
| Regresión con rezagos | **0.845** | 0.864 | 0.897 |
| LightGBM | 0.886 | **0.851** | 0.879 |
| ETS(A,N,A), referencia | 0.948 | – | – |

<p align="center">
  <img src="docs/img/backtesting_global.png" width="90%" alt="Interacción algoritmo por alcance y duelo por municipio">
</p>

Tres hallazgos:

1. **Las variables pesan más que el algoritmo:** con rezagos explícitos y ciclo, ambos superan al ETS en la mayoría de
   los municipios, y la regresión local supera a LightGBM local.
2. **Agrupar es casi tan bueno como modelar uno por uno:** 3 modelos por grupo quedan a 0.006 de MASE de 960 modelos
   locales y son mucho más fáciles de mantener. Un solo modelo para todos empeora, sobre todo en los grupos 2 y 3.
3. **La ganancia viene de agrupar por forma del ciclo:** diez particiones al azar (0.879–0.882) y una por piso
   térmico (0.880) rinden igual que el modelo único; solo DTW mejora (0.851).

---

## Lecciones

- **Diagnosticar antes de automatizar.** AutoARIMA eligió diferenciar ($d = 1$) por un KPSS en el límite y quedó peor
  que el ingenuo en prueba; el EDA y el análisis de residuos llevaron a un modelo mejor y explicable.
- **Los residuos de todos los modelos son una pista, no solo un trámite.** Mostraron qué información faltaba (memoria)
  y en qué modelo incorporarla.
- **Validar y probar en años distintos.** El orden AR elegido en validación (p = 7) no fue el mejor en prueba (p = 2–3):
  se reporta así, sin reelegir con la prueba.
- **Con 52 semanas de prueba la potencia es baja.** Diebold-Mariano no separa a los finalistas: la decisión se apoya
  en validación, residuos y supuestos, no solo en una cifra.
- **En pronóstico de muchas series, la ingeniería de variables y la forma de agrupar importan más que el modelo.**

---

## Estructura

| Ruta | Contenido |
|---|---|
| [`parcial_andalucia.ipynb`](parcial_andalucia.ipynb) | Auditoría, EDA, protocolo, todas las familias de modelos, residuos, regresión dinámica, selección, supuestos y pronóstico |
| [`bono_clustering.ipynb`](bono_clustering.ipynb) | Agrupamiento DTW de 960 municipios (genera `grupos_dtw.csv`) |
| [`experimento_global.ipynb`](experimento_global.ipynb) | EDA agregado, modelos local / por grupo / global con `mlforecast`, controles y exploración adicional |
| [`informe/`](informe/) | Informe en LaTeX, PDF y `figuras.py` (figuras del informe a partir de los notebooks) |
| [`docs/`](docs/) | Imágenes del README y [bitácora del proyecto](docs/bitacora.md) |
| `*.py` + `*.html` | Análisis complementarios exploratorios (protocolo, recursivo frente a directo, redes N-HiTS/N-BEATS) |
| `series/` | Series semanales por municipio (`fecha, tmax, tmin, hrelativa`) |
| `datos_externos/` | Índice ONI (El Niño) de NOAA |
| `resultados_exploracion/` | Caché en parquet de los experimentos, para no reentrenar todo |

Orden de ejecución: `parcial_andalucia` → `bono_clustering` → `experimento_global` → `informe/figuras.py` (desde la
raíz del repositorio).

## Reproducir

```bash
pip install -r requirements.txt   # probado con Python 3.12
jupyter nbconvert --to notebook --execute --inplace parcial_andalucia.ipynb
```

Semillas fijas (Optuna, LightGBM) y versiones fijadas en `requirements.txt`.

## Datos

- **Clima:** AgERA5 (reanálisis ERA5 corregido en superficie), Copernicus Climate Change Service, agregado semanal.
- **ONI:** NOAA Climate Prediction Center.

## Stack

Python · pandas · statsmodels · statsforecast · Prophet · Optuna · mlforecast · LightGBM · scikit-learn · tslearn (DTW) · Plotly ·
matplotlib · LaTeX

---

**Autor:** Juan Camilo Villamizar Aristizabal
