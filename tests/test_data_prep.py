"""Pruebas unitarias de preparación de features (sin Spark)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ml_realtime.config_loader import load_config
from ml_realtime.data_prep import (
    SchemaValidationError,
    compute_derived_features,
    handle_nulls,
    prepare_features,
    validate_schema,
)

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "config")


@pytest.fixture
def config_pt():
    """Carga la configuración real de PT para no duplicar contratos."""
    return load_config(env="pt", config_dir=CONFIG_DIR)


@pytest.fixture
def afiliados_validos() -> pd.DataFrame:
    """Muestra mínima con el esquema de base_afiliados."""
    return pd.DataFrame(
        {
            "id_afiliado": ["a1", "a2", "a3"],
            "edad": [30, 45, 52],
            "antiguedad_meses": [6, 24, 3],
            "tipo_fondo": ["moderado", "mayor_riesgo", "conservador"],
            "saldo_acumulado_cop": [3_000_000.0, 12_000_000.0, 1_500_000.0],
            "frecuencia_aportes_12m": [6, 12, 2],
            "canales_digitales_activos": [2, 1, 0],
            "solicitudes_servicio_6m": [1, 4, 0],
            "ind_retiro": [0, 1, 0],
        }
    )


def test_validate_schema_ok(afiliados_validos, config_pt):
    validate_schema(afiliados_validos, config_pt["required_columns"])


def test_validate_schema_columna_faltante(afiliados_validos, config_pt):
    incompleto = afiliados_validos.drop(columns=["saldo_acumulado_cop"])
    with pytest.raises(SchemaValidationError, match="saldo_acumulado_cop"):
        validate_schema(incompleto, config_pt["required_columns"])


def test_handle_nulls_imputa_mediana_y_categoria(config_pt):
    df = pd.DataFrame(
        {
            "id_afiliado": ["a1", "a2", "a3"],
            "edad": [30, None, 50],
            "antiguedad_meses": [10, 20, 30],
            "tipo_fondo": ["moderado", None, "conservador"],
            "saldo_acumulado_cop": [100.0, 200.0, 300.0],
            "frecuencia_aportes_12m": [1, 2, 3],
            "canales_digitales_activos": [1, 1, 1],
            "solicitudes_servicio_6m": [0, 1, 2],
            "ind_retiro": [0, 1, None],
        }
    )
    limpio = handle_nulls(df, config_pt, for_training=True)

    # La fila sin objetivo se descarta en entrenamiento.
    assert len(limpio) == 2
    # Mediana de edad observada (30 y 50; el nulo no entra) = 40.
    assert limpio.loc[1, "edad"] == 40
    assert limpio.loc[1, "tipo_fondo"] == "desconocido"


def test_handle_nulls_conserva_filas_en_inferencia(config_pt):
    df = pd.DataFrame(
        {
            "id_afiliado": ["a1", "a2"],
            "edad": [30, 40],
            "antiguedad_meses": [10, 20],
            "tipo_fondo": ["moderado", "mayor_riesgo"],
            "saldo_acumulado_cop": [100.0, 200.0],
            "frecuencia_aportes_12m": [1, 2],
            "canales_digitales_activos": [1, 1],
            "solicitudes_servicio_6m": [0, 1],
            "ind_retiro": [0, None],
        }
    )
    limpio = handle_nulls(df, config_pt, for_training=False)
    assert len(limpio) == 2


def test_compute_derived_features_valores_esperados(afiliados_validos, config_pt):
    featured = compute_derived_features(afiliados_validos, config_pt)

    assert featured.loc[0, "tasa_solicitudes_mensual"] == pytest.approx(1 / 6)
    # antigüedad 6 meses: aportes 6 / 6 = 1.0
    assert featured.loc[0, "aportes_por_mes_antiguedad"] == pytest.approx(1.0)
    # antigüedad 24 meses: se topea a 12 → 12 / 12 = 1.0
    assert featured.loc[1, "aportes_por_mes_antiguedad"] == pytest.approx(1.0)
    # antigüedad 3 meses: 2 / 3
    assert featured.loc[2, "aportes_por_mes_antiguedad"] == pytest.approx(2 / 3)
    assert featured.loc[1, "es_fondo_mayor_riesgo"] == 1
    assert featured.loc[0, "es_fondo_mayor_riesgo"] == 0
    assert featured.loc[0, "saldo_por_edad"] == pytest.approx(3_000_000.0 / 30)


def test_prepare_features_pipeline_completo(afiliados_validos, config_pt):
    featured = prepare_features(afiliados_validos, config_pt, for_training=True)
    for column in config_pt["derived_feature_columns"]:
        assert column in featured.columns
    assert len(featured) == 3


def test_prepare_features_error_si_falta_columna(afiliados_validos, config_pt):
    incompleto = afiliados_validos.drop(columns=["tipo_fondo"])
    with pytest.raises(SchemaValidationError, match="tipo_fondo"):
        prepare_features(incompleto, config_pt)


def test_prepare_features_sin_target_cuando_require_target_es_falso(
    afiliados_validos, config_pt
):
    sin_target = afiliados_validos.drop(columns=["ind_retiro"])
    featured = prepare_features(
        sin_target,
        config_pt,
        for_training=False,
        require_target=False,
    )
    assert len(featured) == 3
    assert "tasa_solicitudes_mensual" in featured.columns
