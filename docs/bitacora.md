# Bitácora del proyecto

Memoria de las decisiones, los cambios de rumbo y las lecciones del proyecto: el *por qué* detrás de lo que muestran
los notebooks y el informe.

---

## 1. Decisiones de diseño y su justificación

### Datos y variable
- **`tmax` y no `tmin` ni humedad:** es la de mayor variabilidad en Andalucía (desviación 0.90 °C frente a 0.30 °C de
  `tmin`) y la más ligada al estrés térmico de cultivos y personas.
- **Atípicos conservados:** la regla del rango intercuartílico marca 4 en `tmax`, pero son coherentes con la humedad
  (semanas frías y húmedas, cálidas y secas): son señal climática, no error.

### Protocolo
- **Ventana expansiva, bloques de 4 semanas sin solapamiento:** simula el uso real (reentrenar con todo lo disponible y
  pronosticar el siguiente mes) sin fuga de información.
- **Validación y prueba en años distintos:** en validación compiten decenas de configuraciones y el ganador tiende a
  ser el que tuvo más suerte (*winner's curse*); la prueba, que no interviene en ninguna decisión, mide el error sin
  ese sesgo.
- **El año de validación fue más difícil que el de prueba** (salida de El Niño): el ingenuo pasa de RMSE 0.893 en
  validación a 0.672 en prueba. Por eso casi todos los modelos mejoran en prueba; lo que importa es el orden relativo.

### Métricas
- **RMSE para seleccionar:** castiga más los errores grandes, los más costosos ante extremos térmicos.
- **MASE para comparar entre municipios:** el RMSE está en °C y, al promediarlo entre municipios, pesan más los de
  temperatura variable. El MASE divide por el error del ingenuo del propio municipio. MAPE no sirve: la temperatura en
  °C es una escala de intervalo (el cero es arbitrario).
- **Sesgo** ($\bar e$, con $e = \hat y - y$): indica si el modelo sobreestima o subestima.
- **MAE se quitó del informe:** daba el mismo orden que el MASE y saturaba las tablas.

### Del EDA al modelo elegido
- El EDA dio dos ingredientes: **ciclo anual** ($F_S = 0.69$, aditivo) y **memoria de corto plazo** (ACF 0.73, 0.67
  y 0.64 en los rezagos 1 a 3). La tendencia es débil y oscila con El Niño: no se extrapola.
- En validación, **el ciclo mejoró a todas las familias** y **la tendencia no mejoró a ninguna** (la recta extrapola el
  calentamiento de 2010–2019 y sesga +0.24 °C; Prophet por defecto persigue El Niño).
- **Los residuos de todos los modelos** (incluidas las líneas base) se usaron como pista, no como verificación de
  supuestos: Prophet y la regresión con dummies capturan el ciclo pero dejan memoria (ACF₁ ≈ 0.5).
- **¿Por qué agregar la memoria a la regresión con dummies y no a otro?** ETS no admite rezagos adicionales, Prophet no
  usa rezagos de la serie y el SARIMA ya tiene términos AR. El residuo de la regresión con dummies solo conserva
  memoria, así que su PACF dice directamente cuántos rezagos agregar.
- **Orden p = 7:** la PACF de esos residuos es significativa hasta el rezago 8; AIC elige 8, BIC y HQIC 7; en
  validación gana p = 7 (RMSE 0.579).
- **Estimación:** `AutoReg` de statsmodels, mínimos cuadrados condicionales (MCO condicionado a las primeras p
  observaciones); pronóstico recursivo.
- **ARIMAX con errores AR(7)** (la "regresión dinámica" de Hyndman, estimada por máxima verosimilitud) usa la misma
  información con otra parametrización: ganó al SARIMA en validación, pero perdió en prueba frente al AR(7) + dummies.

### Agrupamiento DTW
- **Perfil anual normalizado** (media de cada semana del año, sin el año de prueba): conserva la señal repetible
  entre años (correlación 0.90 entre 2010–2017 y 2018–2025) y filtra el ruido semanal (0.04 de un año a otro).
- **DTW con banda de 4 semanas:** alinea ciclos ligeramente desfasados sin deformarlos de más.
- **k = 3:** el codo y la silueta coinciden (0.52 frente a 0.36 con k = 2 y 0.45 con k = 4).

### Extensión (960 municipios)
- **Especificación común** (rezagos 1–4 + rezago 52 + mes), respaldada por un EDA agregado de los 960 municipios:
  $F_S$ mediana 0.59–0.64; ADF rechaza la raíz unitaria en el 99 %; sin el ciclo, la PACF es significativa en los
  rezagos 1–5 en el 82–100 % de los municipios y pierde fuerza desde el 6. Rezagos 1–4 por parsimonia (un mes, igual
  al horizonte).
- **Regresión con rezagos frente a LightGBM con la misma información:** así, la diferencia se atribuye al algoritmo.
  La regresión recibe 11 dummies de mes; LightGBM recibe el mes como una sola variable (los árboles no las necesitan).
- **Referencia ETS(A,N,A) local:** el mejor modelo sin rezagos explícitos; la mejora frente a él mide cuánto aportan
  los rezagos individuales.
- **Controles:** diez particiones al azar y una por piso térmico, para separar "agrupar por forma del ciclo" de
  "simplemente dividir los datos".

---

## 2. Cambios de rumbo

- **Andalucía y el experimento nacional estaban mezclados.** Al principio la extensión se presentaba como una
  comparación del AR(7) contra LightGBM, y la elección de los rezagos 1–4 parecía venir del EDA de Andalucía. Se
  separaron: el modelo nacional se llama "regresión con rezagos", tiene su propio EDA agregado y las cifras de
  Andalucía salieron de esa sección.
- **Rezago 5:** también es significativo en la mayoría de municipios. Se decidió no probarlo: el corte en 4 es por
  parsimonia y está declarado; elegir el orden por municipio queda como trabajo futuro.
- **KPSS en el grupo 1:** rechaza la estacionariedad en el 64 % de las series (cambios de nivel). Se dejó explícito en
  las limitaciones en vez de esconderlo.
- **Página 8 como límite duro:** varias veces el informe pasó a 9 páginas; se resolvió quitando repeticiones, no
  reduciendo contenido.

---

## 3. Lecciones

1. **Diagnosticar antes de automatizar.** AutoARIMA eligió $d = 1$ por un KPSS en el límite ($p = 0.064$) y quedó peor
   que el ingenuo en prueba. La búsqueda con Optuna, con $d = 0$ como sugería el EDA, ganó en validación y en prueba.
2. **El análisis de residuos es una herramienta de modelado.** Dijo qué faltaba (memoria) y dónde incorporarlo.
3. **No reelegir con la prueba.** En prueba, p = 2 o 3 habría sido mejor que p = 7; se reporta y se mantiene la
   selección de validación.
4. **Con 52 semanas, las pruebas estadísticas tienen poca potencia.** Diebold-Mariano no separa a los cuatro
   finalistas ni al elegido del ingenuo ($p = 0.43$); la decisión combina validación, residuos y supuestos.
5. **Las variables pesan más que el algoritmo.** Con la misma información, una regresión lineal local le gana a
   LightGBM local; LightGBM solo la alcanza con más datos (por grupo).
6. **Agrupar bien importa más que agrupar.** Particiones al azar o por temperatura no ayudan; agrupar por forma del
   ciclo sí, porque dentro de cada grupo el ciclo es coherente (su importancia en LightGBM sube de 9.5 % a 12–15 %).
7. **Honestidad metodológica también vende.** Declarar las limitaciones (orden común, KPSS, potencia baja) hace más
   creíble el resultado.

---

## 4. Preguntas probables en una sustentación

| Pregunta | Respuesta corta |
|---|---|
| Si hay año de prueba, ¿por qué se selecciona con validación? | Para no usar la prueba en ninguna decisión: si se elige con ella, su error deja de ser una estimación honesta. |
| ¿Por qué casi todos los modelos mejoran en prueba? | El año de validación fue más difícil (salida de El Niño); el ingenuo también mejora (0.893 → 0.672). |
| ¿Por qué el elegido tiene el menor MASE pero no el menor RMSE de prueba? | Los cuatro finalistas quedan a menos de 0.01 °C de RMSE; el MASE se basa en el error absoluto y el RMSE castiga más los errores grandes. Diebold-Mariano no los separa. |
| ¿Por qué comparar contra ETS si ganó la regresión dinámica? | En la extensión, ETS es el mejor modelo sin rezagos explícitos: la mejora frente a él mide el aporte de los rezagos. |
| ¿Mínimos cuadrados condicionales no es MCO? | Es MCO condicionado a las primeras p observaciones (no se modela su distribución); por eso se llama condicional. |
| ¿El pronóstico es recursivo o directo? | Recursivo en todo el informe. La estrategia directa solo se exploró en el notebook. |
| ¿Por qué rezagos 1–4 y no 1–5? | Parsimonia: un mes, igual al horizonte; la PACF pierde fuerza desde el 6. El orden por municipio es trabajo futuro. |
| ¿Por qué no se usaron `tmin` ni la humedad? | El estudio es univariado; un VAR o regresores exógenos son la extensión natural. |
| ¿Por qué LightGBM? | Es el estándar para entrenar un solo modelo con miles de series y predominó en las soluciones ganadoras de la competencia M5. |

---

## 5. Exploración que no entró al informe

En las secciones finales de `experimento_global.ipynb` y en los `*.py` de la raíz:

- Combinación de regresión directa + LightGBM por grupo DTW con corrección de sesgo: MASE 0.787 (0.790 con el sesgo
  aprendido solo en validación). Es optimista: las variantes se eligieron viendo el año de prueba.
- Variantes de Fourier en vez del mes, Box-Cox, variables estáticas, ONI con rezago, intervalos conformales y por
  cuantiles.
- Redes N-HiTS y N-BEATS (`redes_gpu.py`, con GPU) y comparación recursivo frente a directo.
