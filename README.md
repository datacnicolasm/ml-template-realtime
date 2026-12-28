# ml-template-realtime

Plantilla oficial empresarial de **Machine Learning tradicional en modalidad de inferencia en línea (Real-Time / Model Serving)** sobre Azure Databricks. Está pensada para que los equipos de Ciencia de Datos la adopten como estándar de entrenamiento, registro en Unity Catalog y exposición del modelo mediante un endpoint de serving, con trazabilidad en MLflow.

El dominio de referencia es la **retención de afiliados** de un fondo de pensiones y cesantías en Colombia. El objetivo es estimar la probabilidad de retiro (`ind_retiro`) a partir de atributos de afiliación, aportes y uso de canales.

## Principios

1. **Cero valores quemados en el código.** Tablas, modelo, alias, endpoint, hiperparámetros y columnas se leen de `config/<env>.yml` mediante `src/ml_realtime/config_loader.py`.
2. **Pipeline oficial separado de los datos de prueba.** `data_prep.py` solo lee la tabla fuente configurada. Esta plantilla **no genera datos sintéticos**: consume la misma `base_afiliados` y el mismo esquema `retencion` definidos en `ml-template-batch`.
3. **Preprocesamiento encapsulado en MLflow.** El entrenamiento registra un `sklearn.pipeline.Pipeline` completo. `tipo_fondo` no entra como texto crudo al bosque: se imputa y se codifica con `OneHotEncoder(handle_unknown="ignore")`. El endpoint puede recibir JSON crudo.
4. **Notebooks delgados.** Los notebooks de `notebooks/` orquestan e invocan funciones de `src/ml_realtime/`.
5. **Gobierno en Unity Catalog.** Tracking URI `databricks`, registry URI `databricks-uc`, firma, `input_example`, métricas y tags de gobierno (`serving_mode: realtime`). El modelo se resuelve **solo por alias** (`@Challenger` en `pt`/`qa`, `@Champion` en `prod`).
6. **Endpoint como código.** El Model Serving Endpoint se declara en `resources/serving_endpoint.yml`. Databricks exige una versión numérica; esa versión se obtiene resolviendo el alias, nunca se fija a mano en el código Python.
7. **Cómputo serverless.** Los jobs de Asset Bundles no declaran clusters clásicos.
8. **CI/CD alineado a ramas.** `feature/*` → `dev` → `release` → `main`, orquestado por el `Jenkinsfile`.

## Estructura

```text
ml-template-realtime/
├── config/                 # pt.yml, qa.yml, prod.yml
├── notebooks/              # wrappers de exploración y orquestación
├── resources/              # job de entrenamiento y endpoint de serving
├── scripts/                # verificación de tabla fuente y smoke test del endpoint
├── src/ml_realtime/        # paquete Python oficial
├── tests/                  # pruebas unitarias y de contrato JSON
├── databricks.yml          # manifiesto del bundle
├── Jenkinsfile
├── pyproject.toml
└── requirements.txt
```

## Tablas compartidas con ml-template-batch

Esta plantilla **reutiliza** las tablas de entrada del pipeline batch. No crea un seed propio.

| Tabla | Uso |
|-------|-----|
| `<catalogo>.retencion.base_afiliados` | Fuente de afiliados. Debe existir antes de ejecutar el pipeline. |
| `<catalogo>.retencion.features_afiliados` | Features de negocio escritas por `data_prep`. Compatible con batch. |
| `<catalogo>.retencion.modelo_retencion_rt` | Modelo Real-Time registrado en Unity Catalog. |

En PT, `base_afiliados` ya fue poblada por `ml-template-batch`. Para verificar existencia y esquema:

```bash
python scripts/check_input_table.py --env pt
```

El script requiere Spark (Databricks o Databricks Connect). No escribe datos.

## Configuración por entorno

| Entorno | Catálogo | Alias del modelo | Endpoint | `scale_to_zero_enabled` |
|---------|----------|------------------|----------|-------------------------|
| `pt`    | `mlops_pt`   | `Challenger` | `ml-retencion-rt-pt`   | `true` |
| `qa`    | `mlops_qa`   | `Challenger` | `ml-retencion-rt-qa`   | `true` |
| `prod`  | `mlops_prod` | `Champion`   | `ml-retencion-rt-prod` | `false` |

Workspaces:

- PT: `https://adb-7405607081540995.15.azuredatabricks.net`
- QA: `https://adb-7405613046098113.13.azuredatabricks.net`
- PROD: `https://adb-7405610293655697.17.azuredatabricks.net`

Para cambiar de entorno basta con pasar `env` (`pt`, `qa` o `prod`). El loader también acepta la variable `ML_REALTIME_ENV`.

Columnas de entrada del endpoint (JSON crudo):

- Categóricas: `tipo_fondo` (`moderado`, `conservador`, `mayor_riesgo`, `desconocido`).
- Numéricas: `edad`, `antiguedad_meses`, `saldo_acumulado_cop`, `frecuencia_aportes_12m`, `canales_digitales_activos`, `solicitudes_servicio_6m`.

## Features de negocio

A partir de `base_afiliados` se validan las columnas requeridas, se imputan nulos de forma explícita y se calculan las mismas derivadas que en batch, de modo que `features_afiliados` permanece compartida:

- `tasa_solicitudes_mensual`: solicitudes de servicio en 6 meses / 6.
- `aportes_por_mes_antiguedad`: frecuencia de aportes en 12 meses / meses de antigüedad (tope 12).
- `es_fondo_mayor_riesgo`: indicador del fondo `mayor_riesgo`.
- `saldo_por_edad`: saldo acumulado / edad.

Tratamiento de nulos (configurable en el YAML):

- Numéricos: mediana de la columna.
- Categóricos (`tipo_fondo`): valor `desconocido`.
- Filas sin `ind_retiro`: se descartan en la preparación cuando `drop_rows_without_target` está activo (entrenamiento).
- Inferencia sin target: `data_prep` acepta `require_target=False` para preparar features aunque `base_afiliados` no incluya `ind_retiro`.

El modelo en línea se entrena con `numeric_features` y `categorical_features`. El Pipeline registrado imputa, codifica `tipo_fondo` y aplica el `RandomForestClassifier`. Una categoría no vista en entrenamiento no rompe el scoring gracias a `handle_unknown="ignore"`.

## Flujo Real-Time

```text
base_afiliados (compartida con batch)
        → data_prep → features_afiliados
        → train → MLflow UC (@alias)
        → resolver alias a versión numérica
        → Model Serving Endpoint
        → POST /serving-endpoints/<endpoint>/invocations
```

1. **Verificación de fuente:** `scripts/check_input_table.py`.
2. **Entrenamiento:** job serverless `ml-retencion-rt-training-<target>` ejecuta `notebooks/02_orquestador_realtime.py` con `env`.
3. **Serving:** el bundle declara el endpoint. Antes de un deploy se resuelve `model_version` con `MlflowClient().get_model_version_by_alias`.
4. **Smoke test:** `scripts/test_endpoint.py` invoca el endpoint. Las credenciales se leen de `DATABRICKS_HOST` / `DATABRICKS_TOKEN` o del perfil de la CLI.

Los jobs corren en compute serverless. Las dependencias (`ml_realtime` y `pyyaml`) se instalan desde el environment del job.

En `pt` el target usa `mode: development`. Databricks prefija el nombre del endpoint (`dev_<usuario>_ml-retencion-rt-pt`). Tras un deploy, consultar el nombre efectivo y pasarlo a `--endpoint-name` si difiere del YAML.

## MLflow y promoción de modelos

- Se registra firma (`signature`), `input_example`, métricas `accuracy`, `f1_score` y `roc_auc`.
- Tags de gobierno: `environment`, `domain`, `template_version`, `serving_mode: realtime`.
- `pip_requirements` ligeros (`scikit-learn`, `pandas`, `numpy`) para reducir el arranque en frío del endpoint.
- En `pt` y `qa` el entrenamiento asigna el alias `Challenger`.
- En `prod` el endpoint consume `@Champion`. La promoción de `Challenger` a `Champion` es un paso de gobierno posterior.

URI de consumo (nunca un número de versión fijo en el código):

```text
models:/<model_name>@<model_alias>
```

Model Serving exige `entity_version` numérica. `src/ml_realtime/serving.py` resuelve esa versión a partir del alias para trazabilidad y auditoría, y el bundle la recibe como variable `model_version`.

## Contrato JSON del endpoint

Entrada (`dataframe_records`):

```json
{
  "dataframe_records": [
    {
      "edad": 35,
      "antiguedad_meses": 24,
      "saldo_acumulado_cop": 8500000.0,
      "frecuencia_aportes_12m": 10,
      "canales_digitales_activos": 2,
      "solicitudes_servicio_6m": 1,
      "tipo_fondo": "moderado"
    }
  ]
}
```

`validate_inference_payload` rechaza payloads sin `dataframe_records`, columnas faltantes o tipos inválidos.

## Uso local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"

pytest -q
python -m build
databricks bundle validate -t pt -p PT
databricks bundle validate -t qa -p QA
databricks bundle validate -t prod -p PROD
```

Las pruebas unitarias usan pandas y no requieren cluster. Spark solo se usa en Databricks para leer y escribir tablas Delta.

## Asset Bundles

```bash
databricks bundle validate -t pt -p PT
# El deploy se realiza solo cuando el equipo lo autorice:
# 1. Entrenar y registrar el modelo con alias.
# 2. Resolver la versión: python -c "..."  (serving.resolve_model_version_by_alias)
# 3. databricks bundle deploy -t pt -p PT --var model_version=<version>
```

Targets:

- `pt`: workspace real de pruebas, `mode: development`.
- `qa` y `prod`: workspaces reales, `mode: production`, `root_path` explícito.

Mientras el modelo Real-Time no esté registrado, `model_version` usa el default `"1"` solo para validar el manifiesto. Un deploy real debe resolver el alias.

## Invocación del endpoint

```bash
export DATABRICKS_HOST="https://adb-7405607081540995.15.azuredatabricks.net"
export DATABRICKS_TOKEN="<token del workspace>"
python scripts/test_endpoint.py --env pt
# Si development mode prefijó el nombre:
# python scripts/test_endpoint.py --env pt --endpoint-name dev_<usuario>_ml-retencion-rt-pt
```

También puede usarse un perfil de la CLI (`--profile PT`) en lugar de variables de entorno. El script no contiene tokens.

## CI/CD (Jenkins)

| Rama | Entorno | Acción |
|------|---------|--------|
| `feature/*` | — | Test, lint y build |
| `dev` | `pt` | Validar bundle (deploy cuando haya credenciales) |
| `release` | `qa` | Validar bundle |
| `main` | `prod` | Validar bundle |

El stage de Deploy queda parametrizado y comentado hasta disponer de las credenciales de cada workspace.

## Notebooks

- `notebooks/01_exploracion_pt.py`: exploración de tablas del entorno (widget `env`).
- `notebooks/02_orquestador_realtime.py`: orquestación de preparación y entrenamiento (`env`).

## Gobierno y adopción

Esta plantilla es el punto de partida para casos de ML tradicional en línea. Un equipo nuevo debe:

1. Copiar el repositorio y ajustar `config/*.yml` al dominio.
2. Reutilizar las tablas fuente existentes; no generar datos sintéticos en `src/`.
3. Registrar siempre el Pipeline completo en Unity Catalog y consumir por alias.
4. Declarar el endpoint como código y resolver la versión numérica desde el alias.
5. Promover `feature/*` → `dev` → `release` → `main` sin saltarse validaciones.
