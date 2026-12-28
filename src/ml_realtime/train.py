"""Entrenamiento Real-Time del modelo de retención y registro en Unity Catalog.

El preprocesamiento queda encapsulado en un Pipeline de sklearn para que el
endpoint de Model Serving reciba JSON crudo y transforme ``tipo_fondo`` de
forma segura.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional, Sequence, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml_realtime.config_loader import (
    build_model_uri,
    get_governance_tags,
    get_model_input_columns,
    get_spark_session,
    require_columns,
)

LOGGER = logging.getLogger(__name__)

# Dependencias mínimas del contenedor de serving para reducir el cold start.
SERVING_PIP_REQUIREMENTS = (
    "scikit-learn>=1.3,<2",
    "pandas>=2.0,<3",
    "numpy>=1.24,<3",
)


class TrainingError(ValueError):
    """Error de entrenamiento o de insumos insuficientes."""


def configure_mlflow() -> None:
    """Configura tracking y registry de MLflow para Unity Catalog.

    Args:
        None.

    Returns:
        None.

    Raises:
        ImportError: Si MLflow no está disponible en el entorno.
    """
    import mlflow

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")


def read_features_table(config: Mapping[str, Any], spark=None) -> pd.DataFrame:
    """Lee ``features_table`` desde Unity Catalog.

    Args:
        config: Configuración del entorno.
        spark: Sesión Spark opcional.

    Returns:
        Tabla de features en pandas.

    Raises:
        RuntimeError: Si Spark no está disponible.
    """
    spark = spark or get_spark_session()
    return spark.table(config["features_table"]).toPandas()


def get_categorical_model_columns(config: Mapping[str, Any]) -> list[str]:
    """Obtiene las columnas categóricas que entran al pipeline de modelado.

    Args:
        config: Configuración del entorno.

    Returns:
        Lista de columnas categóricas declaradas en ``categorical_features``.

    Raises:
        ConfigError: Si la lista de columnas no es válida.
    """
    return list(require_columns(config, "categorical_features"))


def get_numeric_model_columns(config: Mapping[str, Any]) -> list[str]:
    """Obtiene las columnas numéricas del modelo.

    Args:
        config: Configuración del entorno.

    Returns:
        Lista de columnas numéricas declaradas en ``numeric_features``.

    Raises:
        ConfigError: Si la lista de columnas no es válida.
    """
    return list(require_columns(config, "numeric_features"))


def build_training_pipeline(config: Mapping[str, Any]) -> Pipeline:
    """Construye el pipeline de preprocesamiento + RandomForestClassifier.

    Las columnas numéricas se imputan y las categóricas (por ejemplo
    ``tipo_fondo``) se codifican con ``OneHotEncoder(handle_unknown="ignore")``.
    El texto crudo no entra al bosque.

    Args:
        config: Configuración del entorno, incluye hiperparámetros.

    Returns:
        Pipeline de sklearn listo para entrenar y registrar en MLflow.

    Raises:
        ConfigError: Si faltan listas de columnas en la configuración.
    """
    numeric_features = get_numeric_model_columns(config)
    categorical_features = get_categorical_model_columns(config)
    hyperparameters = dict(config["hyperparameters"])
    numeric_strategy = str(
        config.get("null_handling", {}).get("numeric_strategy", "median")
    ).lower()
    categorical_fill = str(
        config.get("null_handling", {}).get("categorical_fill_value", "desconocido")
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=numeric_strategy)),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=categorical_fill)),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", RandomForestClassifier(**hyperparameters)),
        ]
    )


def select_training_matrices(
    df: pd.DataFrame,
    config: Mapping[str, Any],
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separa matriz de features crudas y variable objetivo.

    Args:
        df: Tabla de features.
        config: Configuración del entorno.

    Returns:
        Tupla ``(features, target)`` con tipos coherentes para el pipeline.

    Raises:
        TrainingError: Si faltan columnas o no hay filas etiquetadas.
    """
    feature_columns = get_model_input_columns(config)
    target_column = config["target_column"]
    categorical_columns = get_categorical_model_columns(config)
    numeric_columns = get_numeric_model_columns(config)

    missing = [column for column in feature_columns + [target_column] if column not in df.columns]
    if missing:
        raise TrainingError(
            "La tabla de features no contiene columnas de entrenamiento: "
            + ", ".join(missing)
        )

    labeled = df.dropna(subset=[target_column]).copy()
    if labeled.empty:
        raise TrainingError("No hay filas etiquetadas para entrenar el modelo.")

    features = labeled[feature_columns].copy()
    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    for column in categorical_columns:
        # El OneHotEncoder espera categorías como texto; no se convierten a número.
        features[column] = features[column].astype(str)

    target = pd.to_numeric(labeled[target_column], errors="coerce").fillna(0).astype(int)
    return features, target


def compute_classification_metrics(
    y_true: pd.Series,
    y_pred: Sequence[Any],
    y_proba: Sequence[Any],
) -> dict[str, float]:
    """Calcula accuracy, f1_score y roc_auc.

    Args:
        y_true: Etiquetas reales.
        y_pred: Predicciones de clase.
        y_proba: Probabilidad de la clase positiva.

    Returns:
        Diccionario de métricas de clasificación.

    Raises:
        ValueError: Si las series de entrada no son consistentes.
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    # roc_auc requiere ambas clases en el conjunto de evaluación.
    if pd.Series(y_true).nunique() < 2:
        metrics["roc_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return metrics


def train_random_forest(
    features: pd.DataFrame,
    target: pd.Series,
    config: Mapping[str, Any],
) -> Tuple[Pipeline, dict[str, float], pd.DataFrame]:
    """Entrena el pipeline completo con hiperparámetros del YAML.

    Args:
        features: Matriz de features crudas, incluyendo categóricas sin codificar.
        target: Variable objetivo.
        config: Configuración del entorno.

    Returns:
        Tupla ``(pipeline, metrics, input_example)``.

    Raises:
        ValueError: Si el split de entrenamiento no es viable.
    """
    training_cfg = config["training"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=float(training_cfg.get("test_size", 0.2)),
        random_state=int(training_cfg.get("random_state", 42)),
        stratify=target if target.nunique() > 1 else None,
    )

    model = build_training_pipeline(config)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    metrics = compute_classification_metrics(y_test, y_pred, y_proba)
    return model, metrics, x_test


def _assign_model_alias(model_name: str, model_alias: str, model_version: str) -> None:
    """Asigna el alias configurado a la versión recién registrada.

    Args:
        model_name: Nombre de tres niveles en Unity Catalog.
        model_alias: Alias de gobierno (`Challenger` o `Champion`).
        model_version: Versión numérica registrada.

    Returns:
        None.

    Raises:
        Exception: Si MLflow no puede asignar el alias.
    """
    from mlflow import MlflowClient

    client = MlflowClient()
    client.set_registered_model_alias(model_name, model_alias, model_version)


def run_training(
    config: Mapping[str, Any],
    spark=None,
    features_df: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Entrena, registra métricas/firma y publica el modelo con el alias del entorno.

    En Databricks configura MLflow con tracking ``databricks`` y registry
    ``databricks-uc``. El consumo posterior debe hacerse solo por alias.
    Se registra el pipeline completo (preprocesamiento + clasificador).

    Args:
        config: Configuración del entorno.
        spark: Sesión Spark de Databricks.
        features_df: Features opcionales para pruebas. En Databricks se lee ``features_table``.

    Returns:
        Diccionario con run_id, URI por alias, versión registrada y métricas.

    Raises:
        TrainingError: Si faltan columnas o no hay filas etiquetadas.
    """
    import mlflow
    import mlflow.sklearn
    from mlflow.models.signature import infer_signature

    spark_session = spark or (None if features_df is not None else get_spark_session())
    featured = features_df if features_df is not None else read_features_table(
        config, spark=spark_session
    )

    features, target = select_training_matrices(featured, config)
    model, metrics, input_example = train_random_forest(features, target, config)

    predictions = model.predict(input_example)
    signature = infer_signature(input_example, predictions)
    tags = get_governance_tags(config)
    model_name = config["model_name"]
    model_alias = config["model_alias"]

    configure_mlflow()
    mlflow.set_experiment(config["experiment_name"])

    with mlflow.start_run(run_name=f"train-rt-{config['environment']}") as run:
        mlflow.set_tags(tags)
        mlflow.log_params(dict(config["hyperparameters"]))
        mlflow.log_metrics({k: v for k, v in metrics.items() if pd.notna(v)})

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example.head(5),
            registered_model_name=model_name,
            pip_requirements=list(SERVING_PIP_REQUIREMENTS),
        )

        registered_version = getattr(model_info, "registered_model_version", None)
        if registered_version is None:
            registered = mlflow.register_model(
                model_uri=f"runs:/{run.info.run_id}/model",
                name=model_name,
            )
            registered_version = registered.version

        _assign_model_alias(model_name, model_alias, str(registered_version))
        LOGGER.info(
            "Modelo registrado en %s con alias %s (versión %s)",
            model_name,
            model_alias,
            registered_version,
        )

        result = {
            "run_id": run.info.run_id,
            "model_name": model_name,
            "model_alias": model_alias,
            "model_uri": build_model_uri(config),
            "model_version": str(registered_version),
            "metrics": metrics,
            "tags": tags,
        }

    return result
