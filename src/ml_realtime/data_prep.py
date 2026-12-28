"""Preparación oficial de features de retención.

Este módulo no genera datos sintéticos. Lee la tabla fuente configurada,
valida el esquema, trata nulos de forma explícita, calcula features de negocio
y persiste el resultado en ``features_table``. Las tablas de entrada se
comparten con ``ml-template-batch``.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ml_realtime.config_loader import get_spark_session, require_columns

LOGGER = logging.getLogger(__name__)


class SchemaValidationError(ValueError):
    """El DataFrame de entrada no cumple el esquema requerido."""


def validate_schema(df: pd.DataFrame, required_columns: Sequence[str]) -> None:
    """Verifica que existan todas las columnas requeridas.

    Args:
        df: Tabla fuente o features en pandas.
        required_columns: Columnas que deben existir según la configuración.

    Returns:
        None.

    Raises:
        SchemaValidationError: Si falta al menos una columna requerida.
    """
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise SchemaValidationError(
            "Faltan columnas requeridas en la tabla fuente: " + ", ".join(missing)
        )


def handle_nulls(
    df: pd.DataFrame,
    config: Mapping[str, Any],
    for_training: bool = True,
) -> pd.DataFrame:
    """Imputa nulos de forma explícita según ``null_handling`` del YAML.

    Args:
        df: Datos de afiliados ya validados.
        config: Configuración del entorno.
        for_training: Si es verdadero, puede descartar filas sin variable objetivo.

    Returns:
        DataFrame con nulos imputados.

    Raises:
        ValueError: Si la estrategia numérica configurada no está soportada.
    """
    result = df.copy()
    null_cfg = config["null_handling"]
    numeric_columns = require_columns(config, "numeric_feature_columns")
    categorical_columns = require_columns(config, "categorical_columns")
    target_column = config["target_column"]
    fill_value = null_cfg.get("categorical_fill_value", "desconocido")
    numeric_strategy = str(null_cfg.get("numeric_strategy", "median")).lower()

    if numeric_strategy != "median":
        raise ValueError(
            f"Estrategia numérica no soportada: '{numeric_strategy}'. Use 'median'."
        )

    for column in numeric_columns:
        if column not in result.columns:
            continue
        series = pd.to_numeric(result[column], errors="coerce")
        median_value = series.median()
        if pd.isna(median_value):
            median_value = 0
        result[column] = series.fillna(median_value)

    for column in categorical_columns:
        if column not in result.columns:
            continue
        result[column] = result[column].astype("object").where(
            result[column].notna(), fill_value
        )
        result[column] = result[column].replace("", fill_value)

    drop_target = bool(null_cfg.get("drop_rows_without_target", True))
    if for_training and drop_target and target_column in result.columns:
        result = result.dropna(subset=[target_column]).copy()
        result[target_column] = pd.to_numeric(result[target_column], errors="coerce")
        result = result.dropna(subset=[target_column]).copy()
        result[target_column] = result[target_column].astype(int)

    return result.reset_index(drop=True)


def compute_derived_features(df: pd.DataFrame, config: Mapping[str, Any]) -> pd.DataFrame:
    """Calcula features de negocio del dominio de retención de afiliados.

    Args:
        df: Datos de afiliados con nulos ya tratados.
        config: Configuración del entorno; aporta el valor de fondo de mayor riesgo.

    Returns:
        DataFrame con las columnas derivadas agregadas.

    Raises:
        KeyError: Si faltan columnas de negocio necesarias para el cálculo.
    """
    result = df.copy()
    high_risk_fund = str(config["high_risk_fund_value"]).strip().lower()

    solicitudes = pd.to_numeric(result["solicitudes_servicio_6m"], errors="coerce").fillna(0)
    antiguedad = pd.to_numeric(result["antiguedad_meses"], errors="coerce").fillna(0)
    aportes = pd.to_numeric(result["frecuencia_aportes_12m"], errors="coerce").fillna(0)
    saldo = pd.to_numeric(result["saldo_acumulado_cop"], errors="coerce").fillna(0)
    edad = pd.to_numeric(result["edad"], errors="coerce").fillna(0)

    result["tasa_solicitudes_mensual"] = solicitudes / 6.0

    # La antigüedad se topea a 12 meses porque la frecuencia de aportes es anual.
    meses_observados = np.minimum(antiguedad.to_numpy(dtype=float), 12.0)
    meses_observados = np.maximum(meses_observados, 1.0)
    result["aportes_por_mes_antiguedad"] = aportes.to_numpy(dtype=float) / meses_observados

    tipo_fondo = result["tipo_fondo"].astype(str).str.strip().str.lower()
    result["es_fondo_mayor_riesgo"] = (tipo_fondo == high_risk_fund).astype(int)

    edad_segura = np.maximum(edad.to_numpy(dtype=float), 1.0)
    result["saldo_por_edad"] = saldo.to_numpy(dtype=float) / edad_segura

    return result


def prepare_features(
    df: pd.DataFrame,
    config: Mapping[str, Any],
    for_training: bool = True,
    require_target: Optional[bool] = None,
) -> pd.DataFrame:
    """Ejecuta el pipeline pandas: validar esquema, imputar nulos y derivar features.

    Args:
        df: Tabla fuente de afiliados.
        config: Configuración del entorno.
        for_training: Controla el descarte de filas sin etiqueta.
        require_target: Si es falso, ``ind_retiro`` deja de ser obligatorio.
            Por defecto replica ``for_training`` para no romper llamadas existentes.

    Returns:
        DataFrame de features listo para entrenamiento o inferencia.

    Raises:
        SchemaValidationError: Si el esquema de entrada o las features derivadas no cumplen el contrato.
    """
    if require_target is None:
        require_target = for_training

    required_columns = list(require_columns(config, "required_columns"))
    if not require_target:
        target_column = config["target_column"]
        required_columns = [column for column in required_columns if column != target_column]

    validate_schema(df, required_columns)
    cleaned = handle_nulls(df, config, for_training=for_training and require_target)
    featured = compute_derived_features(cleaned, config)

    derived = require_columns(config, "derived_feature_columns")
    missing_derived = [column for column in derived if column not in featured.columns]
    if missing_derived:
        raise SchemaValidationError(
            "No se calcularon las features derivadas: " + ", ".join(missing_derived)
        )
    return featured


def read_input_table(config: Mapping[str, Any], spark=None) -> pd.DataFrame:
    """Lee ``input_table`` desde Unity Catalog y la convierte a pandas.

    Args:
        config: Configuración del entorno.
        spark: Sesión Spark opcional.

    Returns:
        Tabla fuente en pandas.

    Raises:
        RuntimeError: Si Spark no está disponible.
    """
    spark = spark or get_spark_session()
    table_name = config["input_table"]
    LOGGER.info("Leyendo tabla fuente %s", table_name)
    sdf = spark.table(table_name)
    return sdf.toPandas()


def write_features_table(
    df: pd.DataFrame,
    config: Mapping[str, Any],
    spark=None,
) -> None:
    """Escribe el DataFrame de features en ``features_table``.

    Args:
        df: Features ya calculadas.
        config: Configuración del entorno, incluye tabla destino y write_mode.
        spark: Sesión Spark opcional.

    Returns:
        None.

    Raises:
        RuntimeError: Si Spark no está disponible.
    """
    spark = spark or get_spark_session()
    table_name = config["features_table"]
    write_mode = str(config["write_mode"]).strip().lower()

    LOGGER.info("Escribiendo %s filas en %s (mode=%s)", len(df), table_name, write_mode)
    sdf = spark.createDataFrame(df)
    (
        sdf.write.format("delta")
        .mode(write_mode)
        .option("overwriteSchema", "true")
        .saveAsTable(table_name)
    )


def run_data_prep(
    config: Mapping[str, Any],
    spark=None,
    for_training: bool = True,
    require_target: bool = True,
    source_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Ejecuta la preparación oficial y persiste ``features_table``.

    Args:
        config: Configuración del entorno.
        spark: Sesión Spark de Databricks.
        for_training: Si es verdadero, descarta filas sin variable objetivo.
        require_target: Si es falso, permite preparar features sin ``ind_retiro``.
        source_df: DataFrame opcional para pruebas. En el pipeline oficial se lee
            ``input_table``; este argumento no genera datos sintéticos.

    Returns:
        DataFrame de features.

    Raises:
        SchemaValidationError: Si la tabla fuente no cumple el esquema.
        RuntimeError: Si se requiere Spark y no está disponible.
    """
    spark_session = spark
    if source_df is None:
        spark_session = spark_session or get_spark_session()
        raw = read_input_table(config, spark=spark_session)
    else:
        raw = source_df

    featured = prepare_features(
        raw,
        config,
        for_training=for_training,
        require_target=require_target,
    )

    # Solo se escribe en Unity Catalog cuando hay sesión Spark (ejecución real).
    if spark_session is not None or source_df is None:
        write_features_table(featured, config, spark=spark_session)

    LOGGER.info("Preparación de features finalizada: %s filas", len(featured))
    return featured
