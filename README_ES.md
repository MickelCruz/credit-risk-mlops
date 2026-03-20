# Credit Risk MLOps

Sistema de predicción de default crediticio construido end-to-end — desde la exploración de datos hasta una API en producción con monitoreo de drift.

El dataset es de una competencia real de Kaggle (Home Credit), con 307,511 solicitudes de crédito y un desbalance severo de 91.9% / 8.1%. Exactamente el tipo de problema que se encuentra en producción.

---

## ¿Qué hace este proyecto?

Predice la probabilidad de que un cliente no pague su crédito. La API recibe los datos del cliente y responde con una recomendación de negocio:

```json
{
  "default_probability": 0.024,
  "recommendation": "APROBAR",
  "risk_level": "BAJO",
  "message": "Probabilidad de default 2.4% — riesgo bajo, crédito recomendado"
}
```

En el conjunto de test el modelo detecta el 68.7% de los defaults reales — equivalente a **RD$ 681,800,000** en pérdidas evitadas.

---

## Stack

- **LightGBM** para el modelo — maneja desbalance de clases nativamente y es el estándar en problemas de crédito
- **MLflow** para registrar cada experimento con sus parámetros y métricas
- **FastAPI** para servir el modelo como API REST
- **Docker** para que todo corra igual en cualquier máquina
- **Evidently** para detectar cuándo los datos de producción empiezan a diferir del entrenamiento
- **SHAP** para explicar por qué el modelo toma cada decisión

---

## Resultados

| Métrica | Valor |
|---|---|
| ROC-AUC | 0.7696 |
| Recall | 0.6755 |
| Precision | 0.1759 |

Usé ROC-AUC como métrica principal en vez de accuracy porque con 91.9% de clase negativa, un modelo que prediga siempre "no default" tendría 91.9% de accuracy sin aprender nada útil.

---

## Algo que me parece interesante

Las features más predictivas según SHAP son `EXT_SOURCE_1/2/3` — scores externos de bureaus de crédito. Pero `CREDIT_TERM`, una feature que construí en el feature engineering (cuota / monto del crédito), aparece en el **top 3 de importancia**. Eso valida que el feature engineering aportó valor real al modelo, no solo las variables originales del dataset.

También encontré que `NAME_EDUCATION_TYPE` tiene un orden natural (Lower secondary → Academic degree) así que usé `LabelEncoder` con orden explícito en vez del `cat.codes` alphabético que usé para las demás categorías. Un detalle pequeño pero importante para que el modelo capture la relación correcta.

---

## Monitoreo de drift

Usé Evidently para simular qué pasaría si los datos de producción cambian. Resultado: con un aumento del 40% en ingresos y una caída del 25% en los scores externos, **6 de 14 features muestran drift significativo** — incluyendo las 2 más importantes del modelo.

Eso significa que sin monitoreo el modelo estaría tomando decisiones con datos completamente distintos a los que aprendió, sin que nadie se diera cuenta.

---

## Cómo correrlo

```bash
git clone https://github.com/tu-usuario/credit-risk-mlops
cd credit-risk-mlops
docker compose up
```

API en `http://localhost:8000/docs`

Para correrlo sin Docker:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Descargar dataset de Kaggle → data/raw/
# Ejecutar notebooks en orden: 01 → 02 → 03 → 04

cd src && python -m uvicorn main:app --reload
```

> El dataset no está incluido (166 MB). Descargarlo de [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) y colocarlo en `data/raw/`.

---

## Lo que viene

- Logging de cada request de la API para monitoreo en tiempo real
- Pipeline de reentrenamiento automático con Prefect cuando el drift supera el 20%
- CI/CD con GitHub Actions
- Análisis de fairness en `CODE_GENDER` y `NAME_EDUCATION_TYPE`

---

**Mickel** — marzo 2026