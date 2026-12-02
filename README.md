# SmartRetail AI
### Retail Demand Forecasting, Stockout Risk & Inventory Optimization

SmartRetail AI is an end-to-end portfolio project that demonstrates a practical retail analytics workflow: ingest sales data, explore business performance, forecast demand, estimate stockout risk, and produce inventory recommendations.

> **Data note:** `data/sample/retail_sales.csv` is synthetic demonstration data generated for this project. It is not real customer or retailer data. Model metrics produced on it are illustrative and must not be presented as real-world performance.

## Features
- Data validation, cleaning, feature engineering and exploratory analysis
- Chronological forecasting evaluation using a seasonal-naive baseline and Random Forest
- Stockout-risk classification with leakage-aware feature selection
- Reorder-point, safety-stock and order-quantity recommendations
- Streamlit analytics dashboard with filters, charts and CSV export
- FastAPI endpoints for forecasts, risk scores and inventory recommendations
- SQLAlchemy persistence with PostgreSQL support and SQLite fallback
- Pytest unit and API tests

## Architecture
```mermaid
flowchart TD
    A[Retail sales CSV] --> B[Validation & preprocessing]
    B --> C[EDA and feature engineering]
    C --> D[Forecasting models]
    C --> E[Stockout risk model]
    D --> F[Forecast service]
    E --> G[Risk service]
    F --> H[Inventory optimizer]
    G --> H
    H --> I[FastAPI]
    H --> J[Streamlit dashboard]
    I --> K[(PostgreSQL / SQLite)]
    J --> K
```

## Repository layout
```text
SmartRetail-AI/
├── app/
│   ├── api/                 # FastAPI routes
│   ├── dashboard/           # Streamlit dashboard
│   ├── database/            # SQLAlchemy models and persistence
│   ├── models/              # Training and inference
│   ├── services/            # Business logic
│   └── utils/               # Data loading and validation
├── data/sample/             # Clearly labelled synthetic CSV
├── docs/                    # Project notes and methodology
├── notebooks/               # EDA notebook starter
├── scripts/                 # Dataset generation and model training
├── tests/                   # Unit and API tests
├── artifacts/               # Generated model files (created at runtime)
├── requirements.txt
└── README.md
```

## Dataset
The included sample dataset contains 4 stores, 12 products and daily records across 2023–2024. All records are synthetic and generated with seasonal and promotional effects.

For a real-data extension, the project can be adapted to the public [Store Item Demand Forecasting dataset](https://www.kaggle.com/competitions/demand-forecasting-kernels-only). Download the data yourself and review the dataset terms before use. The included sample schema is:
`date, store_id, item_id, sales, price, promotion, inventory_on_hand, lead_time_days`.

## Setup
Python 3.10+ recommended.

### 1. Create an environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train models
```bash
python scripts/train_models.py
```
This creates model artifacts and `artifacts/model_metrics.json`.

### 4. Run the dashboard
```bash
streamlit run app/dashboard/streamlit_app.py
```

### 5. Run the API
In another terminal:
```bash
uvicorn app.api.main:app --reload
```
Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## API endpoints
- `GET /health` — service health
- `GET /products` — products in the dataset
- `GET /sales/summary` — aggregate sales summary
- `GET /forecast/{store_id}/{item_id}?horizon=14` — forecast 7, 14 or 30 days
- `GET /stockout-risk/{store_id}/{item_id}` — stockout risk estimate
- `GET /inventory/{store_id}/{item_id}` — reorder recommendation

## Methodology
- **Forecasting:** seasonal-naive baseline (same weekday from the prior week) compared with a Random Forest using calendar, lag and rolling features. Evaluation uses a chronological holdout. MAE and RMSE are reported; MAPE excludes zero actual values.
- **Stockout classification:** target is whether current inventory is below estimated lead-time demand plus safety stock. Features exclude inventory-derived target components to reduce direct target leakage. This is a heuristic risk label, not observed future stockout ground truth.
- **Inventory:** reorder point is average daily demand × lead time + safety stock. Recommended order quantity targets a configurable coverage window.

## Important limitations
- Synthetic data is for demonstration, not business decisions.
- The stockout label is rule-derived; it should be replaced with observed stockout outcomes for production-grade supervised learning.
- The simple forecasting model is a baseline portfolio implementation, not a guarantee of superior forecasting.
- PostgreSQL is supported via `DATABASE_URL`; SQLite is used by default for easy local execution.
- Authentication, authorization, monitoring, CI/CD and production secrets management are not included.

## Testing
```bash
pytest -q
```

## Environment variables
Copy `.env.example` to `.env` and adjust:
```env
DATABASE_URL=sqlite:///./smartretail.db
DATA_PATH=data/sample/retail_sales.csv
```
For PostgreSQL, use a PostgreSQL SQLAlchemy URL, for example:
`postgresql+psycopg://username:password@localhost:5432/smartretail`

## GitHub upload
```bash
git init
git add .
git commit -m "Initial SmartRetail AI project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/SmartRetail-AI.git
git push -u origin main
```

## Resume entry (use only after running and verifying)
**SmartRetail AI – Retail Demand Forecasting & Inventory Optimization** | Python, Pandas, Scikit-learn, FastAPI, Streamlit, SQL
- Built an end-to-end retail analytics application for sales exploration, demand forecasting and inventory recommendations.
- Developed a chronological forecasting workflow comparing a seasonal-naive baseline with Random Forest using MAE and RMSE.
- Implemented stockout-risk scoring and configurable reorder-point and safety-stock calculations.
- Exposed analytics through FastAPI and an interactive Streamlit dashboard.

## License
MIT. See `LICENSE`.
