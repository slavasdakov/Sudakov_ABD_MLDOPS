# README

# Курсовой проект. Судаков Вячеслав

## Установка
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate      # macOS/Linux
pip install -r requirements.txt
```

## Данные
Датасет читается из S3 (`mlops26-course-bucket`, `prepared/train.csv`) через `boto3`.
Секреты — в `.env` (в `.gitignore`).

## Среда
VS Code (Jupyter + Python), kernel — локальный `.venv`.

## Что сделано
- **Чтение из S3** через `boto3` (`read_s3_csv(bucket, key)`), параметры из `.env`.
- **Очистка**: `dropna` по `price`, `drop_duplicates`, отсечение выбросов (`price > 0`, ≤ 99-го квантиля).
- **Train/test**: `train_test_split(test_size=0.2, random_state=42)`.
- **Преобразования**: `ColumnTransformer` — числовые (`SimpleImputer` + `StandardScaler`), категориальные (`SimpleImputer` + `OneHotEncoder`). Настраиваются только на train.
- **Модель**: `HistGradientBoostingRegressor` внутри единого `sklearn.pipeline.Pipeline`.
- **Метрики** на тесте: MAE ≈ 66, RMSE ≈ 105, R2 ≈ 0.59 (baseline MAE ≈ 148, R2 ≈ 0).
- **Артефакт**: `pickle.dump` пайплайна в `model.pkl`; загрузка и предсказания без переобучения (проверка через `np.allclose`).
- Ноутбук `02_pipeline.ipynb` запускается сверху вниз, `random_state=42` везде.

## Docker Batch
- `train.py` — обучение вне ноутбука, параметры S3 из env, модель в `/app/out/model.pkl`.
- `Dockerfile` — `python:3.11-slim` + зависимости из `requirements.txt`.
- `compose.yaml` — сервис `train`, volume `./artifacts:/app/out`, секреты через `${...}` из `.env` хоста.

## Запуск
### Ноутбук
1. Активировать `.venv`, `pip install -r requirements.txt`.
2. Положить `.env` в корень (`YC_KEY_ID`, `YC_ACCESS_KEY`, `YC_BUCKET`, `YC_ENDPOINT`, `YC_REGION`).
3. Открыть `02_pipeline.ipynb`, выбрать kernel из `.venv`, Run All.

### Docker
1. Положить `.env` в корень проекта.
2. `docker compose up --build`.
3. Результат: `artifacts/model.pkl`, код завершения 0, затем стартует api на http://localhost:8000.

###  FastAPI API
1. app.py. Загрузка Pipeline из /app/out/model.pkl при старте через lifespan, без обучения.
2. Dockerfile.api это отдельный образ python:3.11-slim + uvicorn.
3. compose.yaml это сервис api, порт 8000:8000, тот же volume ./artifacts:/app/out, depends_on: train: condition: service_completed_successfully.

## CI
GitHub Actions (`.github/workflows/tests.yml`): на push и pull_request в `master` ставит Python 3.11 и зависимости, запускает `pytest`. Без Docker, S3 и полного обучения.

## MLflow + NLP
`03_mlflow.ipynb`: 4 запуска (baseline OHE vs TF-IDF), логирование params/metrics/model, сравнение через `mlflow.search_runs()`.

## Streamlit
`streamlit run streamlit_app.py`: загрузка CSV с предсказаниями, статистики, гистограмма и boxplot, сравнение базовой и новой выборок.
```

