# Курсовой проект. Судаков Вячеслав

## Установка
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate      # macOS/Linux
pip install pandas numpy scikit-learn boto3 jupyter ipykernel python-dotenv
```

## Данные
Датасет читается из S3 (`mlops26-course-bucket`, `prepared/train.csv`) через `boto3`.
Ключи доступа  в `secretkeys.py` (в `.gitignore`). secretkeys.py (ключи ACCESS_KEY, KEY_ID), .env, .venv/, data/, model.pkl, .ipynb_checkpoints/.

## Среда
VS Code (Jupyter + Python), kernel — локальный `.venv`.

## Что сделано
- **Чтение из S3** через `boto3` (`read_s3_csv(bucket, key)`).
- **Очистка**: `dropna` по `price`, `drop_duplicates`, отсечение выбросов (`price > 0`, ≤ 99-го квантиля).
- **Train/test**: `train_test_split(test_size=0.2, random_state=42)`.
- **Преобразования**: `ColumnTransformer` — числовые (`SimpleImputer` + `StandardScaler`), категориальные (`SimpleImputer` + `OneHotEncoder`). Настраиваются только на train.
- **Модель**: `HistGradientBoostingRegressor` внутри единого `sklearn.pipeline.Pipeline`.
- **Метрики** на тесте: MAE ≈ 66, RMSE ≈ 105, R² ≈ 0.59 (baseline MAE ≈ 148, R² ≈ 0).
- **Артефакт**: `pickle.dump` пайплайна в `model.pkl`; загрузка и предсказания без переобучения (проверка через `np.allclose`).
- Ноутбук `02_pipeline.ipynb` запускается сверху вниз, `random_state=42` везде.


## Запуск
1. Активировать `.venv`, `pip install -r requirements.txt`.
2. Положить `secretkeys.py` в корень.
3. Открыть `02_pipeline.ipynb`, выбрать kernel из `.venv`, Run All.