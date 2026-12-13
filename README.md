# Laboratorio de Minería de Datos - Customer Churn

[![CI/CD](https://github.com/frannsanchez/customer-churn-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/frannsanchez/customer-churn-ml/actions/workflows/ci.yml)

Servicio de Machine Learning que estima la probabilidad de que un cliente de una empresa de telecomunicaciones abandone el servicio (*churn*) y devuelve un nivel de riesgo utilizable por otros sistemas (por ejemplo, un CRM o una campaña de retención).

Proyecto integrador de ISTEA, segundo cuatrimestre 2026.

## Contenido

1. [Problema y objetivo de ML](#1-problema-y-objetivo-de-ml)
2. [Arquitectura](#2-arquitectura)
3. [Estructura del proyecto](#3-estructura-del-proyecto)
4. [Instalación](#4-instalación)
5. [Datos y preprocesamiento](#5-datos-y-preprocesamiento)
6. [Entrenamiento y experimentos (MLflow)](#6-entrenamiento-y-experimentos-mlflow)
7. [Resultados y selección del modelo](#7-resultados-y-selección-del-modelo)
8. [Del Model Registry a la API](#8-del-model-registry-a-la-api)
9. [API REST](#9-api-rest)
10. [Tests](#10-tests)
11. [Docker y Docker Compose](#11-docker-y-docker-compose)
12. [CI/CD (GitHub Actions y GHCR)](#12-cicd-github-actions-y-ghcr)
13. [Despliegue en producción y runbook](#13-despliegue-en-producción-y-runbook)
14. [Trazabilidad](#14-trazabilidad)
15. [Logging](#15-logging)
16. [Monitoreo de drift (Evidently)](#16-monitoreo-de-drift-evidently)
17. [Limitaciones conocidas](#17-limitaciones-conocidas)
18. [Problemas frecuentes](#18-problemas-frecuentes)

---

## 1. Problema y objetivo de ML

| | |
|---|---|
| **Tipo de problema** | Clasificación binaria supervisada |
| **Variable objetivo** | `Churn` (`Yes` / `No`) |
| **Salida principal** | Probabilidad estimada de abandono |
| **Salida derivada** | Nivel de riesgo `LOW` / `MEDIUM` / `HIGH` |
| **Fuera de alcance** | El CRM y las acciones comerciales posteriores a la predicción |

Ejemplo de respuesta del servicio:

```json
{
  "prediction": "CHURN",
  "probability": 0.974,
  "risk_level": "HIGH",
  "model_version": "1",
  "request_id": "71158d52-82b6-4beb-a5ed-975c5605cb4b"
}
```

## 2. Arquitectura

```
GitHub (código) ──► DVC + DagsHub (dataset y modelo exportado)
       │
       └──────────► MLflow + DagsHub (experimentos y Model Registry)
                          │
                          ▼
              customer-churn-model v1  ──export──►  models/ (DVC)
                                                        │
                                                        ▼
                                    FastAPI + Pydantic ─► pytest ─► Docker ─► Docker Compose
                                                                              │
                              GitHub Actions: pytest ─► build ─► smoke test ─► GHCR (imagen versionada)
```

## 3. Estructura del proyecto

```
customer-churn-ml/
├── .github/workflows/
│   └── ci.yml              CI/CD: tests, build, smoke test y publicación en GHCR
├── app/                    API FastAPI
│   ├── main.py             endpoints, logging y request_id
│   └── schemas.py          contratos de entrada/salida (Pydantic)
├── data/raw/               dataset (versionado con DVC, no con Git)
├── models/                 modelo exportado del Model Registry (DVC)
├── monitoring/
│   ├── drift_report.py     análisis de data drift con Evidently
│   └── reports/            reportes HTML y resumen JSON del último análisis
├── notebooks/              exploración inicial y EDA
├── scripts/
│   └── export_model.py     baja una versión del Model Registry a models/
├── src/
│   ├── data/               carga y partición train/test
│   ├── features/           preprocesamiento (ColumnTransformer)
│   ├── training/           experimentos y registro en MLflow
│   ├── evaluation/         métricas
│   └── inference/          carga del modelo, umbral y nivel de riesgo
├── tests/                  tests de inferencia y de la API
├── Dockerfile
├── compose.yaml
├── requirements.txt        entorno completo (desarrollo, entrenamiento, tests)
└── requirements-api.txt    dependencias mínimas de la API (imagen Docker)
```

## 4. Instalación

Repositorios: [GitHub](https://github.com/frannsanchez/customer-churn-ml) (código) y [DagsHub](https://dagshub.com/frannsanchez/customer-churn-ml) (datos, experimentos y modelos).

### Requisitos

| Requisito | Verificación | Notas |
|---|---|---|
| Git | `git --version` | |
| Python 3.14 | `python3 --version` | Es la versión con la que se entrenó el modelo |
| Docker Engine + Docker Compose | `docker --version`, `docker compose version` | En Windows: Docker Desktop. En Linux, para usarlo sin `sudo`: `sudo usermod -aG docker $USER` y volver a iniciar sesión |
| Cuenta de DagsHub y token | — | El token se genera en DagsHub → *User Settings* → *Tokens*. Para registrar runs o hacer `dvc push` hay que ser colaborador del repositorio |

El token es personal: no se comparte, no se sube al repositorio y no se muestra en el video.

### Entorno

```bash
git clone https://github.com/frannsanchez/customer-churn-ml.git
cd customer-churn-ml

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` es el entorno completo: API, entrenamiento, DVC, MLflow y tests. `requirements-api.txt` tiene solo lo que necesita la API, y es lo que instala la imagen Docker.

Todos los comandos de este README se ejecutan desde la raíz del repositorio y con el entorno virtual activado.

### Credenciales

No hay credenciales en el repositorio ni en la imagen Docker. Cada integrante usa su propio token de DagsHub.

**MLflow** (para entrenar o exportar modelos):

```bash
cp .env.example .env              # Windows: copy .env.example .env
```

Completar `.env`:

```
MLFLOW_TRACKING_URI=https://dagshub.com/frannsanchez/customer-churn-ml.mlflow
MLFLOW_TRACKING_USERNAME=<usuario de DagsHub>
MLFLOW_TRACKING_PASSWORD=<token de DagsHub>
```

**DVC** (para bajar datos y modelo). En DagsHub, el token se usa como access key y también como secret key:

```bash
dvc remote modify origin --local access_key_id <token>
dvc remote modify origin --local secret_access_key <token>
```

`.env` y `.dvc/config.local` están excluidos de Git. Aunque el repositorio de DagsHub sea público, `dvc pull` requiere un token.

### Recuperar datos y modelo

```bash
dvc pull
```

Descarga los archivos que no están en Git: el dataset (`data/raw/customer_churn_historical.csv`) y el modelo exportado (`models/customer-churn-model/`).

Para verificar: `dvc status` tiene que responder `Data and pipelines are up to date.`, y `models/customer-churn-model/` tiene que contener `model.skops` y `metadata.json`.

## 5. Datos y preprocesamiento

- **Dataset:** 7.043 clientes y 20 columnas: datos demográficos, servicios contratados, tipo de contrato, método de pago y cargos.
- **Target desbalanceado:** el 26,4 % de los clientes hace churn.
- **Limpieza** (`src/data/crear_dataset.py`): se descarta `customerID`, que no es un predictor válido, y se convierte `TotalCharges` a numérico. Tiene 26 nulos, que corresponden a clientes nuevos.
- **Partición:** 80/20 estratificada por `Churn`, con `random_state=42`. El set de test no se usa para entrenar.
- **Pipeline de scikit-learn** (`src/features/build_features.py`), el mismo en entrenamiento y en inferencia:

```
Categóricas: SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown="ignore")
Numéricas:   SimpleImputer(median)        → StandardScaler
          → Estimador
```

El preprocesamiento y el estimador se guardan juntos como un único `Pipeline`. Por eso la API aplica exactamente las mismas transformaciones que se usaron al entrenar.

El EDA (dimensiones, tipos, nulos, distribución del target y asociación de variables con `Churn`) está en `notebooks/`.

## 6. Entrenamiento y experimentos (MLflow)

El entrenamiento se ejecuta desde Python, sin notebooks. Los experimentos están definidos en `MODEL_CONFIGS` (`src/training/train.py`) y cada ejecución queda registrada en MLflow, en DagsHub.

```bash
python -m src.training.train                                      # todos los experimentos
python -m src.training.train --experiment exp12_logistic_regression_all_balanced
python -m src.training.train --experiment <nombre> --register     # además lo registra en el Model Registry
```

Requieren el `.env` configurado. Cada ejecución crea runs nuevos en DagsHub. `--register` crea una versión nueva en el Model Registry: usarlo solo cuando el equipo decida cambiar de modelo.

Cada run registra:
- **Parámetros:** las variables usadas y los hiperparámetros del estimador.
- **Métricas:** precision, recall, F1, ROC-AUC y la matriz de confusión desglosada (`tn`, `fp`, `fn`, `tp`).
- **Modelo:** el pipeline completo, en formato `skops`.
- **Tags de trazabilidad:** `mlflow.source.git.commit` (commit del código) y `data_md5` (hash DVC del dataset).

Los experimentos se pueden ver en DagsHub, en la pestaña **Experiments**: https://dagshub.com/frannsanchez/customer-churn-ml

## 7. Resultados y selección del modelo

### Métrica prioritaria

Un **falso negativo** es un cliente que estaba por irse y el modelo lo clasificó como estable: se pierde sin que se haya intentado retenerlo. Un **falso positivo**, en cambio, cuesta una acción de retención (un llamado o un descuento) dirigida a alguien que no se iba a ir.

Como perder un cliente suele costar más que una acción de retención, se prioriza el **recall** (la proporción de churners detectados). Se lo acompaña con el **F1**, para no aceptar modelos que logren buen recall marcando a todos como churn, y con el **ROC-AUC**, que mide qué tan bien el modelo ordena a los clientes según su riesgo. Accuracy no se usa: con un 74 % de clientes que no hacen churn, un modelo que siempre responde "No" ya obtiene un 74 %.

### Comparación de experimentos (set de test, 1.409 clientes, 372 churners)

| Experimento | Modelo | Variables | Precision | Recall | F1 | ROC-AUC | FN |
|---|---|---|---|---|---|---|---|
| exp2 | DummyClassifier (baseline) | 3 | 0.000 | 0.000 | 0.000 | 0.500 | 372 |
| exp1 | DecisionTree | 3 | 0.000 | 0.000 | 0.000 | 0.550 | 372 |
| exp3 | DecisionTree | 4 | 0.300 | 0.290 | 0.295 | 0.524 | 264 |
| exp4 | LogisticRegression | 4 | 0.000 | 0.000 | 0.000 | 0.540 | 372 |
| exp5 | DecisionTree | 5 | 0.419 | 0.422 | 0.420 | 0.606 | 215 |
| exp6 | DecisionTree (+tenure) | 6 | 0.352 | 0.387 | 0.369 | 0.566 | 228 |
| exp7 | DecisionTree (+Contract) | 6 | 0.421 | 0.403 | 0.412 | 0.602 | 222 |
| exp8 | DecisionTree (+InternetService) | 6 | 0.382 | 0.387 | 0.385 | 0.581 | 228 |
| exp9 | DecisionTree (Contract en lugar de PaperlessBilling) | 5 | 0.420 | 0.395 | 0.407 | 0.600 | 225 |
| exp10 | RandomForest | 5 | 0.441 | 0.320 | 0.371 | 0.663 | 253 |
| exp11 | LogisticRegression | todas (19) | **0.663** | 0.449 | 0.535 | **0.812** | 205 |
| **exp12** | **LogisticRegression, balanced** | **todas (19)** | 0.480 | 0.720 | 0.576 | **0.812** | 104 |
| exp13 | DecisionTree (max_depth=5), balanced | todas (19) | 0.465 | **0.731** | 0.568 | 0.790 | **100** |
| exp14 | RandomForest, balanced | todas (19) | 0.507 | 0.688 | **0.584** | 0.805 | 116 |
| exp15 | RandomForest ajustado, balanced_subsample | todas (19) | 0.485 | 0.726 | 0.581 | 0.802 | 102 |

### Qué muestran los experimentos

1. **Con pocas variables (exp1 a exp10), ningún modelo supera ampliamente al baseline.** Varios predicen "No" para todos los clientes (recall 0), igual que el Dummy.
2. **Usar todas las variables es el cambio más importante**: el ROC-AUC sube de 0.66 a 0.81 (exp10 → exp11).
3. **`class_weight="balanced"` compensa el desbalance de clases**: con el mismo modelo, el recall pasa de 0.45 a 0.72 y los falsos negativos bajan de 205 a 104 (exp11 → exp12).
4. Con todas las variables y balanceo, **los cuatro modelos rinden parecido** (F1 entre 0.57 y 0.58).

### Modelo seleccionado: exp12 (LogisticRegression con todas las variables y `class_weight="balanced"`)

- **Mejor ROC-AUC (0.812)**: es el que mejor ordena a los clientes por riesgo, y eso es lo que usan los niveles LOW/MEDIUM/HIGH.
- **Detecta al 72 % de los clientes que se van**. Está a menos de 1,1 puntos del mejor recall (exp13), que tiene peor ROC-AUC.
- **Es más simple e interpretable** que los modelos de ensamble: los coeficientes permiten explicar qué variables aumentan el riesgo. Ante un rendimiento similar, se elige la solución más simple.
- **Matriz de confusión en test:** TN 747, FP 290, FN 104, TP 268.

Está registrado en el Model Registry como **`customer-churn-model` versión 1**.

## 8. Del Model Registry a la API

La API no se conecta a MLflow en tiempo de ejecución. La versión registrada se exporta una vez a `models/` y se versiona con DVC.

Para cambiar el modelo que sirve la API:

```bash
python -m src.training.train --experiment <nombre> --register   # 1. registrar (crea la versión N)
python -m scripts.export_model --version <N>                    # 2. exportar a models/
dvc add models/customer-churn-model && dvc push                 # 3. versionar el modelo
git add models/customer-churn-model.dvc && git commit -m "..."  # 4. fijar la versión en Git
docker compose up --build -d                                    # 5. reconstruir la imagen
```

El export genera, junto al modelo, un `metadata.json` con la versión registrada, el `run_id`, el commit de Git y el hash de los datos.

Esta decisión hace que los tests y la imagen Docker funcionen sin credenciales y que la imagen no contenga secretos. Además, la versión del modelo que sirve la API queda fijada en Git, a través del archivo `.dvc`.

## 9. API REST

La documentación interactiva (Swagger) está en **http://localhost:8000/docs**. La raíz `/` redirige ahí.

### Probar desde Swagger

1. Desplegar un endpoint, hacer click en **Try it out** y después en **Execute**. La respuesta aparece debajo, en **Responses**.
2. En `POST /predict` ya viene cargado un cliente de ejemplo (contrato mensual, fibra óptica, 2 meses de antigüedad), que devuelve riesgo `HIGH`.
3. Algunas pruebas:
   - `"Contract": "Two year"`, `"tenure": 60`, `"TotalCharges": 5000` → el riesgo baja a `LOW`.
   - `"Contract": "Weekly"` → error **422**: Pydantic rechaza el valor.
4. Al final de la página, en **Schemas**, están los contratos con los valores permitidos para cada campo.

En Windows conviene probar desde Swagger antes que con `curl`, porque PowerShell maneja las comillas de otra forma.

### `GET /health`

Indica si el servicio está operativo, qué versión de la aplicación corre y qué modelo tiene cargado.

```json
{
  "status": "ok",
  "app_version": "1.0.1",
  "git_commit": "<commit completo del que se construyó la imagen>",
  "model_loaded": true,
  "model_name": "customer-churn-model",
  "model_version": "1",
  "run_id": "4261771b72fa42aca608cf1fa3867b3e"
}
```

Devuelve **503** con `"status": "unavailable"` si el modelo no se pudo cargar.

`app_version` y `git_commit` los fija el CI al construir la imagen (`1.0.0` para el tag `v1.0.0`, `main` para un push a `main`). En desarrollo, o con una imagen construida a mano, valen `dev` y `unknown`.

### `POST /predict`

Recibe las 19 características de un cliente, con los mismos nombres que las columnas del dataset.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No",
       "tenure":2,"PhoneService":"Yes","MultipleLines":"No",
       "InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No",
       "DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes",
       "StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes",
       "PaymentMethod":"Electronic check","MonthlyCharges":95.5,"TotalCharges":190.2}'
```

| Campo de respuesta | Descripción |
|---|---|
| `prediction` | `CHURN` si `probability ≥ 0.50`; si no, `NO_CHURN` |
| `probability` | Probabilidad estimada de churn (de 0 a 1) |
| `risk_level` | `LOW`, `MEDIUM` o `HIGH` (ver tabla siguiente) |
| `model_version` | Versión del Model Registry que generó la predicción |
| `request_id` | Identificador del request. Se toma del header `X-Request-ID` si viene; si no, se genera uno |

### Niveles de riesgo

Los umbrales se definieron observando cómo se distribuyen las probabilidades del modelo en el set de test:

| Nivel | Probabilidad | % de clientes | Churn real del grupo | % del total de churners |
|---|---|---|---|---|
| LOW | < 0.40 | 52 % | 9 % | 19 % |
| MEDIUM | 0.40 – 0.70 | 26 % | 32 % | 32 % |
| HIGH | ≥ 0.70 | 21 % | 61 % | 50 % |

El grupo **HIGH** concentra la mitad de los clientes que se van en solo un 21 % de la base. Es el grupo prioritario para una campaña de retención. El grupo LOW tiene un churn real de 9 %, tres veces menor que el promedio.

El umbral de decisión de 0.50 se mantiene porque el modelo se entrenó con `class_weight="balanced"`: con ese umbral, el modelo ya favorece el recall (0.72).

### Validación y errores

Los contratos están definidos con Pydantic en `app/schemas.py`. Las variables categóricas solo aceptan los valores del dataset, las numéricas tienen rangos (`tenure` entre 0 y 120, cargos ≥ 0) y se rechazan los campos desconocidos (por ejemplo, `customerID`). `TotalCharges` es opcional: si falta, el pipeline lo imputa.

| Código | Cuándo |
|---|---|
| 200 | Predicción correcta |
| 422 | La entrada no cumple el contrato: falta un campo, el tipo es incorrecto, el valor no está permitido o hay un campo extra |
| 503 | El modelo no está cargado |
| 500 | Error inesperado durante la inferencia (queda registrado en el log con su `request_id`) |

Ejemplo de error 422 con `"Contract": "Weekly"`:

```json
{
  "detail": [{
    "type": "literal_error",
    "loc": ["body", "Contract"],
    "msg": "Input should be 'Month-to-month', 'One year' or 'Two year'",
    "input": "Weekly"
  }]
}
```

## 10. Tests

```bash
pytest
```

Resultado esperado: `26 passed`. Los tests usan el modelo real, así que requieren haber hecho `dvc pull`.

| Archivo | Qué cubre |
|---|---|
| `tests/test_predictor.py` | Carga del modelo y de su metadata; error si falta el modelo; estructura y tipos de una predicción válida; coherencia entre el umbral y la predicción; imputación de `TotalCharges`; sanity check de negocio (un contrato largo implica menos riesgo); límites de los niveles de riesgo |
| `tests/test_api.py` | `/health`; `/predict` válido y estructura de la respuesta; propagación del `request_id`; coincidencia de versión entre `/health` y `/predict`; Swagger; entradas inválidas (categoría inexistente, valor fuera de rango, tipo incorrecto, campo faltante, campo extra, body vacío) → 422; servicio sin modelo → 503 |

## 11. Docker y Docker Compose

La imagen incluye solo lo necesario para servir el modelo: Python 3.14 slim, `requirements-api.txt`, `app/`, `src/inference/` y el modelo exportado. No incluye datos, credenciales ni el código de entrenamiento. Corre con un usuario sin privilegios y tiene `HEALTHCHECK` sobre `/health`.

```bash
docker compose up --build -d      # construir y levantar
docker compose ps                 # estado (debe decir "healthy")
docker compose logs -f            # logs en vivo
docker compose down               # detener
```

También se puede construir la imagen por separado con `docker build -t customer-churn-api:local .`. Después de cambiar el código hay que volver a correr `docker compose up --build -d`.

Para levantar la API sin Docker, durante el desarrollo: `uvicorn app.main:app --reload`.

| Variable de entorno | Default | Uso |
|---|---|---|
| `API_PORT` | `8000` | Puerto publicado en el host (`API_PORT=8080 docker compose up -d`) |
| `LOG_LEVEL` | `INFO` | Nivel de logging |
| `MODEL_DIR` | `/app/models/customer-churn-model` | Carpeta del modelo dentro del contenedor |
| `APP_VERSION`, `GIT_COMMIT` | `dev`, `unknown` | Versión y commit que informa `/health`. Se fijan al construir la imagen con `--build-arg` (lo hace el CI) |

Flujo completo, desde cero:

```
git clone → pip install → dvc pull → pytest → docker compose up --build → POST /predict
```

## 12. CI/CD (GitHub Actions y GHCR)

El workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) corre en cada push o pull request a `main` y en cada tag de versión. Tiene dos jobs encadenados:

```
Tests:   checkout → Python 3.14 → pip install → dvc pull (modelo) → pytest
              │
              │  si algún test falla, se corta acá: no se construye ni se publica nada
              ▼
Docker:  dvc pull (modelo) → docker build → smoke test (/health y /predict) → push a GHCR
```

El smoke test levanta el contenedor recién construido, espera a que `/health` responda y hace una predicción real con el ejemplo del contrato. Si la imagen no arranca o no carga el modelo, no se publica.

| Evento | Se publica en GHCR |
|---|---|
| Pull request a `main` | Nada: solo tests, build y smoke test |
| Push a `main` | `:main` y `:sha-<commit>` |
| Tag `vX.Y.Z` (por ejemplo `v1.0.0`) | `:X.Y.Z`, `:X.Y`, `:sha-<commit>` y `:latest` |

La imagen es `ghcr.io/frannsanchez/customer-churn-ml`. En producción siempre se usa un tag fijo (`:1.0.0` o `:sha-<commit>`), nunca `:latest`, para saber exactamente qué versión está corriendo. Cada imagen lleva además la etiqueta OCI `org.opencontainers.image.revision` con el commit del que se construyó:

```bash
docker pull ghcr.io/frannsanchez/customer-churn-ml:1.0.0
docker inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' \
  ghcr.io/frannsanchez/customer-churn-ml:1.0.0
```

### Configuración necesaria (una sola vez)

| Qué | Dónde | Para qué |
|---|---|---|
| Secret `DAGSHUB_TOKEN` | GitHub → Settings → Secrets and variables → Actions | `dvc pull` del modelo. Usar un token de DagsHub dedicado al CI, no el personal |
| Visibilidad pública del paquete | GitHub → Packages → `customer-churn-ml` → Package settings | Que la imagen se pueda bajar sin credenciales (por defecto nace privada) |

La publicación en GHCR usa el `GITHUB_TOKEN` que GitHub genera en cada ejecución, así que no requiere otro secret.

### Publicar una versión

```bash
git tag -a v1.0.0 -m "Versión 1.0.0"
git push origin v1.0.0
```

El workflow del tag publica `ghcr.io/frannsanchez/customer-churn-ml:1.0.0`. El estado de cada ejecución se ve en la pestaña **Actions** del repositorio.

## 13. Despliegue en producción y runbook

El servicio corre en una VM de Google Cloud, distinta a las máquinas de desarrollo:

| | |
|---|---|
| Máquina | Compute Engine `e2-micro` (2 vCPU compartidas, 1 GB de RAM + 1 GB de swap), región `us-central1` |
| Sistema | Ubuntu 24.04 LTS (x86/64), Docker Engine con el plugin de Compose |
| Puerto | 80 (regla de firewall "Allow HTTP traffic") → 8000 del contenedor |
| Archivos en el servidor | Solo `~/churn/compose.prod.yaml` y `~/churn/.env` |

El servidor no tiene el código, ni DVC, ni Python, ni credenciales: baja la imagen pública que publicó el CI en GHCR, que ya trae el modelo adentro. [`compose.prod.yaml`](compose.prod.yaml) usa `image:` en vez de `build:`, reinicia el contenedor si el proceso termina y rota los logs (3 archivos de 10 MB) para no llenar el disco.

### Preparar un servidor nuevo (una sola vez)

```bash
# Docker + plugin de Compose (si falla con "Could not get lock", esperar a que
# termine la actualización automática del primer arranque y repetir)
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER          # cerrar la sesión SSH y volver a entrar

# 1 GB de swap: la e2-micro tiene poca RAM
sudo fallocate -l 1G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
# Usar la swap solo como último recurso, para que la API no quede paginada en disco
echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-swappiness.conf
# Docker necesita reenvío de paquetes para que el tráfico de afuera llegue al contenedor.
# La imagen de Google Cloud lo desactiva en /etc/sysctl.d/60-gce-network-security.conf;
# este archivo se aplica después (orden alfabético) y lo deja activado
echo 'net.ipv4.ip_forward=1' | sudo tee /etc/sysctl.d/99-docker-forward.conf
sudo sysctl --system

# Archivo de despliegue y versión a desplegar
mkdir -p ~/churn && cd ~/churn
curl -fsSLO https://raw.githubusercontent.com/frannsanchez/customer-churn-ml/main/compose.prod.yaml
echo "IMAGE_TAG=1.0.1" > .env
```

### Runbook

Todos los comandos se corren en el servidor, dentro de `~/churn`. Compose lee la versión a desplegar (`IMAGE_TAG`) del archivo `.env`.

| Acción | Comando |
|---|---|
| Levantar el servicio | `docker compose -f compose.prod.yaml up -d` |
| Ver el estado (tiene que decir `healthy`) | `docker compose -f compose.prod.yaml ps` |
| Ver los logs en vivo | `docker compose -f compose.prod.yaml logs -f` |
| Buscar una predicción por su `request_id` | `docker compose -f compose.prod.yaml logs \| grep <request_id>` |
| Detener el servicio | `docker compose -f compose.prod.yaml down` |
| Actualizar a una versión nueva | editar `IMAGE_TAG` en `.env` y correr `docker compose -f compose.prod.yaml pull && docker compose -f compose.prod.yaml up -d` |
| Volver a la versión anterior (rollback) | poner el tag anterior en `.env` y correr el mismo comando de actualización |
| Verificar qué está corriendo | `curl -s localhost/health`: devuelve versión de la app, commit y versión del modelo |

`IMAGE_TAG` siempre es una versión fija (`1.0.0`) o un commit (`sha-<commit>`), nunca `latest` ni `main`: esos tags se mueven, y no permitirían saber con certeza qué código está corriendo.

Desde afuera, la API queda en `http://<IP_DEL_SERVIDOR>/docs` (la IP externa figura en Compute Engine → VM instances).

### Versiones desplegadas

| Versión | Cambios |
|---|---|
| `v1.0.0` | Entrega final: API, CI/CD, despliegue y monitoreo de drift |
| `v1.0.1` | Predicción de calentamiento al arrancar. En el servidor, la primera predicción después de cada deploy tardaba ~19 s (`latency_ms=18810.6` en los logs) porque recién ahí se cargaban partes de pandas y scikit-learn; las siguientes, ~25 ms. Ahora ese costo lo paga el arranque, antes de que `/health` responda |

Es un ejemplo del flujo de actualización: el problema se detectó en los logs de producción, se corrigió, el CI publicó `:1.0.1` y en el servidor alcanzó con cambiar `IMAGE_TAG` y correr `pull && up -d`. Si la versión nueva fallara, el rollback es volver a `IMAGE_TAG=1.0.0`.

### Cómo detectar fallas

| Qué | Cómo se ve | Qué hacer |
|---|---|---|
| Servicio caído | `/health` no responde o devuelve 503; `ps` muestra `unhealthy` o el contenedor reiniciándose | Revisar `logs --tail 50`. Si el proceso termina, `restart: unless-stopped` lo vuelve a levantar; un contenedor `unhealthy` que sigue corriendo **no** se reinicia solo |
| API inaccesible desde afuera, pero `healthy` adentro | `curl localhost/health` responde en la VM; desde afuera, `http://<IP>/` da timeout | `sysctl net.ipv4.ip_forward`: si da `0`, el reenvío está apagado y Docker no puede pasar el tráfico al contenedor. Ver "Preparar un servidor nuevo". Si da `1`, revisar la regla `default-allow-http` del firewall de Google Cloud |
| Errores HTTP | Líneas con `status=4xx` o `status=5xx` en los logs | `logs \| grep "status=5"`; el `request_id` lleva al traceback del error |
| Latencia alta | `latency_ms` crece en forma sostenida (en el servidor ronda 2 ms en `/health` y 25–35 ms en `/predict`) | Revisar CPU y memoria con `free -h`, `uptime` y `docker stats --no-stream`; la e2-micro tiene CPU limitada |

## 14. Trazabilidad

Desde cualquier predicción se puede reconstruir qué la generó y cómo llegó al servidor:

```
Predicción                   request_id → línea de log con model_version=1 y app_version=1.0.1
        ↓
/health del servidor         app_version = 1.0.1, git_commit = <commit>, model_version = 1, run_id = 4261771b...
        │
        ├── Aplicación ─────────────────────────────────────────────────────────────
        │   Servidor (GCP)           ~/churn/.env: IMAGE_TAG=1.0.1
        │   Imagen en GHCR           ghcr.io/frannsanchez/customer-churn-ml:1.0.1
        │                            (label org.opencontainers.image.revision = <commit>)
        │   GitHub Actions           run del tag v1.0.1: tests en verde → build → smoke test → push
        │   Git                      tag v1.0.1 = <commit> (código de la API)
        │
        └── Modelo ─────────────────────────────────────────────────────────────────
            Model Registry           customer-churn-model v1
            MLflow (DagsHub)         run exp12_logistic_regression_all_balanced (run_id 4261771b...)
                                     tags: mlflow.source.git.commit = 4ed5c0a, data_md5 = 1785717...
            Git                      commit 4ed5c0a (código con el que se entrenó)
            DVC                      data/raw/customer_churn_historical.csv.dvc (mismo md5)
```

La información del modelo también está en `models/customer-churn-model/metadata.json`, dentro de la imagen.

## 15. Logging

La API registra el inicio del servicio (con el modelo y la versión cargados) y, por cada request, el `request_id`, el método, la ruta, el código HTTP y la latencia. En cada predicción registra además el resultado, la probabilidad, el nivel de riesgo y la versión del modelo. Los errores se registran con su traceback. El header `X-Request-ID` de la respuesta permite asociar cada predicción con su línea de log.

```
INFO - churn-api - Predicción de calentamiento completada en <n> ms
INFO - churn-api - Servicio iniciado - app 1.0.1 (commit <commit>) - modelo customer-churn-model v1 (run_id=4261771b...)
INFO - churn-api - request_id=16e87779-... prediction=CHURN probability=0.9740 risk_level=HIGH model_version=1 app_version=1.0.1
INFO - churn-api - request_id=16e87779-... method=POST path=/predict status=200 latency_ms=44.0
```

## 16. Monitoreo de drift (Evidently)

Los logs responden si el servicio funciona. El drift responde otra pregunta: **¿los clientes sobre los que predecimos se siguen pareciendo a los clientes con los que entrenamos?** Si cambian, el modelo puede empezar a predecir mal aunque el servicio funcione perfecto.

```bash
python -m monitoring.drift_report     # requiere dvc pull (dataset y modelo)
```

El script compara la **referencia** (el set de entrenamiento, 5.634 clientes) contra dos lotes, y en los dos agrega como columna la probabilidad que predice el modelo, para medir también el drift de la salida:

| Escenario | Qué es | Para qué |
|---|---|---|
| `control` | El set de test (1.409 clientes) sin modificar | Viene de la misma distribución: no debería haber drift. Verifica que el método no da falsas alarmas |
| `simulado` | El set de test con tres cambios de negocio plausibles: (1) la mitad de los contratos anuales y bianuales pasa a mensual, (2) el 35 % de los clientes son altas recientes de 0 a 6 meses, (3) aumento del 15 % en el cargo mensual | Simula un lote de producción unos meses después, con una campaña comercial y un aumento de precios |

Evidently elige el test según el tipo de variable: distancia de **Wasserstein** normalizada para las numéricas y distancia de **Jensen-Shannon** para las categóricas, con umbral 0,1 en ambos casos.

### Resultados

| | Referencia | Control | Simulado |
|---|---|---|---|
| Variables con drift | — | **0 de 19** | **4 de 19** |
| Drift en la probabilidad predicha | — | No | **Sí** (Wasserstein 0,72) |
| Probabilidad media de churn | 0,422 | 0,418 | **0,623** |
| Clientes predichos como CHURN | 39,5 % | 39,6 % | **66,8 %** |
| Riesgo LOW / MEDIUM / HIGH | — | 52 % / 26 % / 21 % | **26 % / 24 % / 50 %** |

Variables con drift en el escenario simulado:

| Variable | Método | Score | Interpretación |
|---|---|---|---|
| `tenure` | Wasserstein | 0,61 | Llegan muchos clientes nuevos: es el cambio más fuerte |
| `TotalCharges` | Wasserstein | 0,48 | No se modificó directamente: cambia porque depende de `tenure` y del cargo mensual |
| `MonthlyCharges` | Wasserstein | 0,41 | El aumento de precios desplaza toda la distribución |
| `Contract` | Jensen-Shannon | 0,17 | Crece la proporción de contratos mensuales |

Las otras 15 variables quedan con scores de 0,02 o menos, igual que en el control.

### Interpretación

- **El método detecta lo que cambió, y solo eso.** En el control no hay falsas alarmas; en el simulado aparecen exactamente las variables tocadas, más `TotalCharges`, que deriva de ellas.
- **Este drift sí afecta al modelo.** Las variables que cambiaron están entre las de más peso en la regresión logística: los coeficientes más grandes son `Contract = Month-to-month` (+1,22), `Contract = Two year` (−1,06), `MonthlyCharges` (+1,06) y `tenure` (−0,53). Más contratos mensuales, cargos más altos y menos antigüedad empujan todos hacia el churn. Por eso el modelo pasa de marcar como HIGH al 21 % de los clientes a marcar al 50 %.
- **Drift no significa reentrenar.** El reporte muestra que las entradas cambiaron, no que el modelo empeoró. Puede que esos clientes realmente tengan más riesgo, y entonces el modelo está haciendo bien su trabajo. Lo que corresponde es investigar el origen del cambio (acá, una campaña y un aumento de precios conocidos), esperar a tener etiquetas reales (qué clientes efectivamente se fueron) para medir recall y precision, y recién con eso decidir si recalibrar los umbrales, reentrenar con datos nuevos o no hacer nada.
- **Impacto operativo inmediato:** con el doble de clientes en HIGH, el equipo de retención recibiría el doble de casos. Aunque el modelo esté bien, eso puede exigir revisar la capacidad del equipo o el umbral de riesgo.

Los reportes interactivos quedan en [`monitoring/reports/`](monitoring/reports/): `drift_control.html` y `drift_simulado.html`, que se abren en el navegador sin conexión, y `drift_summary.json`, con el detalle por variable. El escenario simulado usa una semilla fija, así que el análisis es reproducible.

## 17. Limitaciones conocidas

- **Probabilidades no calibradas:** `class_weight="balanced"` hace que el modelo sobreestime la probabilidad de churn. Las probabilidades sirven para ordenar a los clientes por riesgo, pero no deben leerse como probabilidades reales.
- **Umbrales definidos sobre el set de test:** lo ideal sería un set de validación separado. Con más datos se podrían ajustar usando validación cruzada.
- **Costos estimados en forma cualitativa:** la priorización del recall no se basa en costos reales de retención ni en el valor de cada cliente.
- **Un solo dataset histórico:** no hay datos reales de producción. El análisis de drift usa un lote simulado, y no se pudo medir el desempeño del modelo con datos nuevos porque eso requiere etiquetas reales (saber qué clientes efectivamente se fueron).
- **Monitoreo manual:** los logs y el drift se revisan a mano. En un entorno real se centralizarían los logs, se programaría el análisis de drift sobre las requests reales y se agregarían alertas (por ejemplo, si `/health` falla o crece la latencia).

## 18. Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| `permission denied ... docker.sock` | El usuario no está en el grupo `docker`, o todavía no volvió a iniciar sesión después de agregarlo. Ver [Requisitos](#requisitos). No usar `sudo docker`. |
| `dvc pull` responde `Unable to locate credentials`, 401 o 403 | Falta configurar el token de DVC (ver [Credenciales](#credenciales)): que el repositorio sea público no alcanza. Si el token ya está configurado, verificar que el usuario sea colaborador en DagsHub. |
| `port is already allocated` al levantar Docker | El puerto 8000 está ocupado. Usar otro: `API_PORT=8080 docker compose up -d` y abrir http://localhost:8080/docs |
| `pytest` falla con `FileNotFoundError` en `models/` | Falta hacer `dvc pull`. |
| `/health` devuelve 503 | El contenedor no encuentra el modelo. Hacer `dvc pull` y reconstruir la imagen con `docker compose up --build -d`. |
| La terminal queda trabada mostrando `(END)` después de `git log` | Es el paginador de Git: salir con `q`. |
| El workflow falla en "Descargar el modelo" con `Falta el secret DAGSHUB_TOKEN` o 401 | El secret no está cargado o el token fue revocado. Generar uno nuevo en DagsHub y actualizar el secret en GitHub. |
| `docker pull ghcr.io/...` responde `denied` o `unauthorized` | El paquete sigue privado. Cambiar la visibilidad a pública en Package settings. |
