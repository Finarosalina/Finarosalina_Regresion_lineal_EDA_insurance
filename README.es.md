# Predicción del coste del seguro médico — EDA y regresión lineal

Predicción del coste anual del seguro médico a partir de variables demográficas y de estilo de vida, con un análisis exploratorio de datos (EDA) y un modelo base de regresión lineal.

Proyecto realizado en el bootcamp de Data Science de 4Geeks Academy (2025).

## Dataset

- Fuente: [`medical_insurance_cost.csv`](https://raw.githubusercontent.com/4GeeksAcademy/linear-regression-project-tutorial/main/medical_insurance_cost.csv) (4Geeks Academy)
- 1.338 registros y 7 variables: `age`, `sex`, `bmi`, `children`, `smoker`, `region` y la variable objetivo `charges` (coste médico anual)

## Proceso

1. **Limpieza**: eliminación de 1 fila duplicada.
2. **Análisis univariante**: distribuciones y diagramas de caja de todas las variables. `charges` tiene una fuerte asimetría a la derecha (la mayoría por debajo de 15.000, con una cola larga hasta unos 63.000).
3. **Tratamiento de outliers**
   - IMC: eliminación de valores extremos (IMC ≥ 47) tras comprobar su efecto sobre `charges`.
   - Charges: comparación de límites IQR a 1,5×IQR (demasiado agresivo: eliminaría a la mayoría de los fumadores) y a 3×IQR. Se mantiene el corte a 3×IQR (charges < 52.184).
4. **Análisis multivariante**: mapas de calor de correlaciones y gráficos de variables categóricas frente a la variable objetivo.
   - Ser fumador es, con diferencia, el factor que más encarece el seguro, tanto en hombres como en mujeres.
   - La edad muestra una correlación positiva clara; el IMC, más débil.
   - Sexo, región y número de hijos tienen una correlación despreciable.
5. **Selección de variables**: `age`, `bmi`, `smoker`.
6. **Modelado**: división train/test 80/20, escalado Min-Max de las variables numéricas y `LinearRegression` (scikit-learn).

## Resultados

| Métrica | Test |
|---|---|
| R² | 0,76 |
| RMSE | ≈ 5.750 |

Al añadir `sex` o `children` el modelo empeoraba, por lo que se descartaron.

Nota sobre los coeficientes: `pd.factorize` codifica las categorías por orden de aparición, así que en este dataset `smoker = yes → 0` y `no → 1`. Por eso el coeficiente negativo de `smoker_n` significa que los no fumadores tienen un coste unos 23.000 menor, coherente con el EDA.

## Posibles mejoras

- Codificar `smoker` de forma explícita (yes = 1) para facilitar la interpretación.
- Añadir la interacción fumador × IMC.
- Probar modelos no lineales (árboles de decisión, gradient boosting) y validación cruzada.

## Tecnologías

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · Jupyter

## Estructura del repositorio

```
data/
  raw/              # dataset original
  interim/          # datos intermedios
  processed/        # dataset limpio (ds_minimo.csv)
models/
src/
  explore.ipynb     # EDA y modelo
  app.py            # código exportado del notebook
  utils.py          # funciones auxiliares
requirements.txt
```

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
jupyter notebook src/explore.ipynb
```

Basado en la plantilla de proyectos de data science de 4Geeks Academy.

## Autora

María Pais Fajin — [GitHub](https://github.com/Finarosalina) · [LinkedIn](https://www.linkedin.com/in/maria-pais-fajin)
