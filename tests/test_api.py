from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_sales_summary():
    response = client.get("/sales/summary")
    assert response.status_code == 200
    assert response.json()["rows"] > 0
