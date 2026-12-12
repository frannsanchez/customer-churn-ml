"""
Análisis de data drift con Evidently.

Compara los datos de referencia (el set de entrenamiento del modelo) contra dos lotes:

  control    el set de test, sin modificar. Viene de la misma distribución que el
             entrenamiento, así que NO debería detectarse drift: sirve para verificar
             que el método no da falsas alarmas.

  simulado   un lote de "producción" construido a partir del set de test con cambios
             de negocio plausibles (ver simulate_production_batch). Acá SÍ debería
             detectarse drift, y el reporte muestra en qué variables y cuánto.

En los dos casos se agrega como columna la probabilidad de churn que predice el modelo,
para ver si el cambio en las entradas también cambia la salida del modelo.

Uso (desde la raíz del repo, con el dataset y el modelo descargados con `dvc pull`):

    python -m monitoring.drift_report

Genera en monitoring/reports/:
    drift_control.html, drift_simulado.html   reportes interactivos de Evidently
    drift_summary.json                        resumen por variable y de las predicciones
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from src.data.crear_dataset import TARGET, get_train_test_indices, load_raw_data
from src.inference.predictor import POSITIVE_CLASS, ChurnPredictor, get_risk_level

DATA_PATH = Path("data/raw/customer_churn_historical.csv")
REPORTS_DIR = Path("monitoring/reports")
PREDICTION_COLUMN = "churn_probability"
SIMULATION_SEED = 42

# Parámetros del escenario simulado (ver simulate_production_batch)
SHARE_TO_MONTHLY = 0.50       # contratos anuales/bianuales que pasan a mensual
SHARE_NEW_CUSTOMERS = 0.35    # clientes reemplazados por altas recientes
NEW_CUSTOMER_MAX_TENURE = 6   # antigüedad máxima (meses) de un alta reciente
PRICE_INCREASE = 0.15         # aumento del cargo mensual


def simulate_production_batch(df: pd.DataFrame, seed: int = SIMULATION_SEED) -> pd.DataFrame:
    """
    Simula un lote de producción unos meses después del entrenamiento, con tres cambios:

    1. Campaña comercial que empuja planes mensuales: la mitad de los contratos de
       uno o dos años pasa a "Month-to-month".
    2. Campaña de captación: el 35 % de los clientes son altas recientes (0 a 6 meses).
       Para ellos TotalCharges se recalcula como tenure * MonthlyCharges.
    3. Aumento de precios del 15 % en el cargo mensual.

    El resto de las variables no se toca, así que el reporte debería marcar drift solo
    en Contract, tenure, MonthlyCharges y TotalCharges (derivada de las dos anteriores).
    """
    rng = np.random.default_rng(seed)
    batch = df.copy()

    long_contract = batch["Contract"] != "Month-to-month"
    to_monthly = long_contract & (rng.random(len(batch)) < SHARE_TO_MONTHLY)
    batch.loc[to_monthly, "Contract"] = "Month-to-month"

    new_customer = rng.random(len(batch)) < SHARE_NEW_CUSTOMERS
    batch.loc[new_customer, "tenure"] = rng.integers(0, NEW_CUSTOMER_MAX_TENURE + 1, new_customer.sum())

    batch["MonthlyCharges"] = (batch["MonthlyCharges"] * (1 + PRICE_INCREASE)).round(2)
    batch.loc[new_customer, "TotalCharges"] = (
        batch.loc[new_customer, "tenure"] * batch.loc[new_customer, "MonthlyCharges"]
    ).round(2)

    return batch


def add_predictions(df: pd.DataFrame, predictor: ChurnPredictor) -> pd.DataFrame:
    """Agrega la probabilidad de churn que predice el modelo en producción."""
    pipeline = predictor.pipeline
    features = list(pipeline.feature_names_in_)
    positive_idx = list(pipeline.classes_).index(POSITIVE_CLASS)
    out = df[features].copy()
    out[PREDICTION_COLUMN] = pipeline.predict_proba(out)[:, positive_idx]
    return out


def prediction_stats(df: pd.DataFrame) -> dict:
    """Resumen de la salida del modelo sobre un lote."""
    proba = df[PREDICTION_COLUMN]
    risk = proba.map(get_risk_level).value_counts(normalize=True)
    return {
        "rows": int(len(df)),
        "mean_probability": round(float(proba.mean()), 4),
        "predicted_churn_share": round(float((proba >= 0.5).mean()), 4),
        "risk_share": {level: round(float(risk.get(level, 0.0)), 4) for level in ("LOW", "MEDIUM", "HIGH")},
    }


def build_data_definition(df: pd.DataFrame) -> DataDefinition:
    numeric = ["tenure", "MonthlyCharges", "TotalCharges", PREDICTION_COLUMN]
    # SeniorCitizen es 0/1: se analiza como categórica, no como continua
    categorical = [c for c in df.columns if c not in numeric]
    return DataDefinition(numerical_columns=numeric, categorical_columns=categorical)


def parse_column_results(snapshot_dict: dict) -> list[dict]:
    """Extrae del snapshot de Evidently el resultado por columna."""
    columns = []
    for metric in snapshot_dict["metrics"]:
        config = metric["config"]
        if not config["type"].endswith("ValueDrift"):
            continue
        method, threshold, value = config["method"], config["threshold"], float(metric["value"])
        # Los tests estadísticos devuelven un p-valor (drift si es MENOR al umbral);
        # las distancias (Wasserstein, Jensen-Shannon) devuelven una magnitud (drift si es MAYOR o igual)
        is_p_value = "p_value" in method
        drifted = value < threshold if is_p_value else value >= threshold
        columns.append({
            "column": config["column"],
            "method": method,
            "threshold": threshold,
            "score": round(value, 4),
            "drift_detected": bool(drifted),
        })
    return sorted(columns, key=lambda c: (not c["drift_detected"], c["column"]))


def run_scenario(name: str, reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    definition = build_data_definition(reference)
    report = Report([DataDriftPreset()])
    snapshot = report.run(
        current_data=Dataset.from_pandas(current, data_definition=definition),
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
    )
    html_path = REPORTS_DIR / f"drift_{name}.html"
    snapshot.save_html(str(html_path))

    columns = parse_column_results(snapshot.dict())
    feature_columns = [c for c in columns if c["column"] != PREDICTION_COLUMN]
    drifted = [c["column"] for c in feature_columns if c["drift_detected"]]
    return {
        "report": str(html_path),
        "features_analyzed": len(feature_columns),
        "features_drifted": drifted,
        "drift_share": round(len(drifted) / len(feature_columns), 4),
        "prediction_drift": next(c["drift_detected"] for c in columns if c["column"] == PREDICTION_COLUMN),
        "predictions": prediction_stats(current),
        "columns": columns,
    }


def print_scenario(name: str, result: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"Variables con drift: {len(result['features_drifted'])}/{result['features_analyzed']}"
          f" -> {', '.join(result['features_drifted']) or 'ninguna'}")
    print(f"Drift en la salida del modelo: {'sí' if result['prediction_drift'] else 'no'}")
    p = result["predictions"]
    print(f"Probabilidad media: {p['mean_probability']:.3f} | predichos CHURN: {p['predicted_churn_share']:.1%}"
          f" | riesgo LOW/MEDIUM/HIGH: " + " / ".join(f"{v:.1%}" for v in p["risk_share"].values()))
    print(f"Reporte: {result['report']}")


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_data(DATA_PATH)
    train_idx, test_idx = get_train_test_indices(df)
    predictor = ChurnPredictor()

    reference = add_predictions(df.loc[train_idx], predictor)
    control = add_predictions(df.loc[test_idx], predictor)
    simulated = add_predictions(simulate_production_batch(df.loc[test_idx].drop(columns=[TARGET])), predictor)

    summary = {
        "model_version": predictor.model_version,
        "reference": {"description": "set de entrenamiento", **prediction_stats(reference)},
        "simulation": {
            "seed": SIMULATION_SEED,
            "share_to_monthly": SHARE_TO_MONTHLY,
            "share_new_customers": SHARE_NEW_CUSTOMERS,
            "new_customer_max_tenure": NEW_CUSTOMER_MAX_TENURE,
            "price_increase": PRICE_INCREASE,
        },
        "scenarios": {
            "control": run_scenario("control", reference, control),
            "simulado": run_scenario("simulado", reference, simulated),
        },
    }

    summary_path = REPORTS_DIR / "drift_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    ref = summary["reference"]
    print(f"Referencia (entrenamiento): {ref['rows']} filas | probabilidad media {ref['mean_probability']:.3f}"
          f" | predichos CHURN {ref['predicted_churn_share']:.1%}")
    for name, result in summary["scenarios"].items():
        print_scenario(name, result)
    print(f"\nResumen: {summary_path}")


if __name__ == "__main__":
    main()
