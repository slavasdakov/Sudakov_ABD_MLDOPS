# Курсовой проект. Судаков Вячеслав

## Установка
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate      # macOS/Linux
pip install pandas numpy jupyter ipykernel python-dotenv
```

## Источник данных
Данные: датасет из S3.
Файл `data/<file>.csv` кладётся локально, в репозиторий не попадает.
Ключи доступа — в `secretkeys.py` (в `.gitignore`).

## Среда
Открываю ноутбуки в VS Code (расширения Jupyter + Python).
Kernel: локальный `.venv`.