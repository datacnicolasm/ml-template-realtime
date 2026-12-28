"""Contrato de inferencia en línea y resolución de alias para Model Serving.

Valida payloads JSON, construye ejemplos de invocación y obtiene la versión
numérica apuntada por el alias de Unity Catalog. El consumo de gobierno
permanece por alias; la versión numérica solo se usa porque Model Serving
exige ``entity_version``.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import pandas as pd

from ml_realtime.config_loader import get_model_input_columns, require_columns
from ml_realtime.train import configure_mlflow, get_categorical_model_columns, get_numeric_model_columns

LOGGER = logging.getLogger(__name__)

DATAFRAME_RECORDS_KEY = "dataframe_records"


class ServingContractError(ValueError):
    """El payload de inferencia no cumple el contrato del endpoint."""


class AliasResolutionError(RuntimeError):
    """No fue posible resolver la versión asociada al alias del modelo."""


def get_required_payload_columns(config: Mapping[str, Any]) -> list[str]:
    """Columnas obligatorias de cada registro JSON de inferencia.

    Args:
        config: Configuración del entorno.

    Returns:
        Lista de columnas crudas esperadas por el Pipeline registrado.

    Raises:
        ConfigError: Si las listas de features no son válidas.
    """
    return get_model_input_columns(config)


def _coerce_records(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Extrae la lista ``dataframe_records`` del payload de serving.

    Args:
        payload: Cuerpo JSON de invocación.

    Returns:
        Lista de registros.

    Raises:
        ServingContractError: Si el payload no tiene el formato esperado.
    """
    if not isinstance(payload, Mapping):
        raise ServingContractError("El payload de inferencia debe ser un diccionario JSON.")

    if DATAFRAME_RECORDS_KEY not in payload:
        raise ServingContractError(
            f"El payload debe incluir la clave '{DATAFRAME_RECORDS_KEY}'."
        )

    records = payload[DATAFRAME_RECORDS_KEY]
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ServingContractError(
            f"'{DATAFRAME_RECORDS_KEY}' debe ser una lista de registros."
        )
    if not records:
        raise ServingContractError(
            f"'{DATAFRAME_RECORDS_KEY}' no puede estar vacío."
        )

    coerced: list[Mapping[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ServingContractError(
                f"El registro en la posición {index} debe ser un objeto JSON."
            )
        coerced.append(record)
    return coerced


def _validate_record_types(
    frame: pd.DataFrame,
    config: Mapping[str, Any],
) -> None:
    """Verifica tipos numéricos y categóricos del DataFrame de inferencia.

    Args:
        frame: Registros ya convertidos a pandas.
        config: Configuración del entorno.

    Returns:
        None.

    Raises:
        ServingContractError: Si alguna columna tiene tipos inválidos.
    """
    numeric_columns = get_numeric_model_columns(config)
    categorical_columns = get_categorical_model_columns(config)

    for column in numeric_columns:
        coerced = pd.to_numeric(frame[column], errors="coerce")
        invalid_mask = coerced.isna() & frame[column].notna()
        if bool(invalid_mask.any()):
            raise ServingContractError(
                f"La columna numérica '{column}' contiene valores no numéricos."
            )

    for column in categorical_columns:
        for value in frame[column].tolist():
            if value is None or (isinstance(value, float) and pd.isna(value)):
                continue
            if not isinstance(value, str):
                raise ServingContractError(
                    f"La columna categórica '{column}' debe recibirse como texto."
                )


def validate_inference_payload(payload: dict, config: dict) -> pd.DataFrame:
    """Valida el payload JSON de serving y lo convierte a DataFrame.

    Args:
        payload: Cuerpo JSON con ``dataframe_records``.
        config: Configuración del entorno.

    Returns:
        DataFrame con las columnas del modelo, listo para el Pipeline.

    Raises:
        ServingContractError: Si faltan columnas, hay tipos inválidos o el formato es incorrecto.
    """
    records = _coerce_records(payload)
    required_columns = get_required_payload_columns(config)
    frame = pd.DataFrame.from_records(records)

    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ServingContractError(
            "Faltan columnas requeridas en el payload: " + ", ".join(missing)
        )

    _validate_record_types(frame, config)

    numeric_columns = get_numeric_model_columns(config)
    categorical_columns = get_categorical_model_columns(config)
    result = frame[required_columns].copy()
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in categorical_columns:
        result[column] = result[column].astype("object")
    return result


def resolve_model_version_by_alias(model_name: str, model_alias: str) -> str:
    """Obtiene la versión exacta apuntada por el alias del modelo.

    Model Serving exige una versión numérica. El alias sigue siendo la fuente
    de gobierno; la versión se resuelve solo para trazabilidad y auditoría.

    Args:
        model_name: Nombre de tres niveles en Unity Catalog.
        model_alias: Alias (`Challenger` o `Champion`).

    Returns:
        Versión numérica como texto.

    Raises:
        AliasResolutionError: Si MLflow no puede resolver el alias.
        ValueError: Si el nombre o el alias están vacíos.
    """
    resolved_name = str(model_name).strip()
    resolved_alias = str(model_alias).strip()
    if not resolved_name or not resolved_alias:
        raise ValueError("model_name y model_alias son obligatorios para resolver la versión.")

    from mlflow import MlflowClient

    configure_mlflow()
    client = MlflowClient()
    try:
        model_version = client.get_model_version_by_alias(resolved_name, resolved_alias)
    except Exception as exc:
        raise AliasResolutionError(
            f"No se pudo resolver la versión del modelo {resolved_name}@{resolved_alias}: {exc}"
        ) from exc

    version = str(model_version.version)
    LOGGER.info(
        "Alias %s@%s resuelto a la versión %s",
        resolved_name,
        resolved_alias,
        version,
    )
    return version


def build_sample_payload(config: dict) -> dict:
    """Genera un payload JSON de ejemplo válido para pruebas de contrato.

    Los valores son ilustrativos y no sustituyen datos de producción. Las
    columnas se toman de la configuración para no hardcodear el contrato.

    Args:
        config: Configuración del entorno.

    Returns:
        Diccionario con ``dataframe_records`` listo para invocar el endpoint.

    Raises:
        ConfigError: Si faltan las listas de features en la configuración.
    """
    numeric_columns = list(require_columns(config, "numeric_features"))
    categorical_columns = list(require_columns(config, "categorical_features"))

    # Valores de ejemplo coherentes con el dominio de retención de afiliados.
    sample_numeric = {
        "edad": 35,
        "antiguedad_meses": 24,
        "saldo_acumulado_cop": 8_500_000.0,
        "frecuencia_aportes_12m": 10,
        "canales_digitales_activos": 2,
        "solicitudes_servicio_6m": 1,
    }
    sample_categorical = {
        "tipo_fondo": "moderado",
    }

    record: dict[str, Any] = {}
    for column in numeric_columns:
        if column not in sample_numeric:
            raise ServingContractError(
                f"No hay valor de ejemplo definido para la feature numérica '{column}'."
            )
        record[column] = sample_numeric[column]
    for column in categorical_columns:
        if column not in sample_categorical:
            raise ServingContractError(
                f"No hay valor de ejemplo definido para la feature categórica '{column}'."
            )
        record[column] = sample_categorical[column]

    return {DATAFRAME_RECORDS_KEY: [record]}


def prepare_endpoint_model_version(config: Mapping[str, Any]) -> dict[str, str]:
    """Resuelve alias y versión para preparar el despliegue del endpoint.

    Args:
        config: Configuración del entorno.

    Returns:
        Diccionario con nombre, alias, versión y URI de consumo por alias.

    Raises:
        AliasResolutionError: Si el alias no puede resolverse.
    """
    from ml_realtime.config_loader import build_model_uri

    model_name = str(config["model_name"])
    model_alias = str(config["model_alias"])
    model_version = resolve_model_version_by_alias(model_name, model_alias)
    return {
        "model_name": model_name,
        "model_alias": model_alias,
        "model_version": model_version,
        "model_uri": build_model_uri(config),
        "endpoint_name": str(config["endpoint_name"]),
    }
