# Methodology and interpretation

## Forecasting
The project creates lagged demand features and calendar features, then compares a Random Forest model with a seasonal-naive lag-7 baseline. The split is chronological by date. This is a teaching/portfolio baseline; a production study should use rolling-origin backtesting, per-store/item evaluation, prediction intervals and stronger seasonal models where appropriate.

## Stockout proxy label
The binary label is generated from recent average demand, lead time and estimated safety stock. Because the label is constructed from a heuristic rather than observed future stockout events, the classifier demonstrates a workflow but does not prove real-world stockout prediction capability. A stronger version should collect actual stockout outcomes and inventory replenishment events.

## Inventory policy
The reorder point uses expected lead-time demand plus safety stock. The target stock covers lead time plus an additional configurable number of days. Validate these assumptions against real supplier lead times, service-level targets and business constraints before operational use.
