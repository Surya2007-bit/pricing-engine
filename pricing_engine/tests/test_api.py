"""
tests/test_api.py

Run with:  pytest tests/ -v
"""

import sys
import pathlib

# Allow importing app from sibling directory
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "app"))

import pytest
from fastapi.testclient import TestClient
from main import app  # noqa: E402 – needs sys.path manipulation above

client = TestClient(app)

# ── Fixture: minimal valid house payload ────────────────────────────────────
VALID_HOUSE = {
    "Gr_Liv_Area": 1500,
    "Overall_Qual": 6,
    "Year_Built": 1990,
    "Year_Remod_Add": 2005,
    "First_Flr_SF": 1000,
    "Full_Bath": 2,
    "Bedroom_AbvGr": 3,
    "TotRms_AbvGrd": 7,
    "Lot_Area": 8000,
}


# ── Tests ────────────────────────────────────────────────────────────────────
def test_health_returns_ok():
    """GET /health must return 200 with status OK."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "OK"


def test_predict_returns_number():
    """POST /predict must return a positive numeric price."""
    resp = client.post("/predict", json=VALID_HOUSE)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    price = body["predicted_price_usd"]
    assert isinstance(price, (int, float)), "Price must be a number"
    assert price > 0, "Predicted price must be positive"


def test_predict_includes_inference_time():
    """Response must include inference_time_ms field."""
    resp = client.post("/predict", json=VALID_HOUSE)
    assert resp.status_code == 200
    assert "inference_time_ms" in resp.json()
    assert resp.json()["inference_time_ms"] >= 0


def test_negative_bedrooms_rejected():
    """Validation should reject negative bedroom count."""
    bad_payload = {**VALID_HOUSE, "Bedroom_AbvGr": -1}
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_quality_out_of_range_rejected():
    """Overall quality must be 1–10; 11 should fail validation."""
    bad_payload = {**VALID_HOUSE, "Overall_Qual": 11}
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_remod_before_built_rejected():
    """Year_Remod_Add before Year_Built should fail validation."""
    bad_payload = {**VALID_HOUSE, "Year_Built": 2000, "Year_Remod_Add": 1990}
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_high_quality_costs_more_than_low():
    """A luxury mansion should be priced higher than a tiny shack."""
    mansion = {
        "Gr_Liv_Area": 4000,
        "Overall_Qual": 10,
        "Year_Built": 2010,
        "Year_Remod_Add": 2015,
        "First_Flr_SF": 2000,
        "Full_Bath": 4,
        "Bedroom_AbvGr": 5,
        "TotRms_AbvGrd": 12,
        "Lot_Area": 20000,
        "Garage_Cars": 3.0,
        "Garage_Area": 900.0,
        "Total_Bsmt_SF": 2000.0,
    }
    shack = {
        "Gr_Liv_Area": 400,
        "Overall_Qual": 1,
        "Year_Built": 1920,
        "Year_Remod_Add": 1920,
        "First_Flr_SF": 400,
        "Full_Bath": 1,
        "Bedroom_AbvGr": 1,
        "TotRms_AbvGrd": 3,
        "Lot_Area": 3000,
        "Garage_Cars": 0.0,
        "Garage_Area": 0.0,
        "Total_Bsmt_SF": 0.0,
    }
    price_mansion = client.post("/predict", json=mansion).json()["predicted_price_usd"]
    price_shack   = client.post("/predict", json=shack).json()["predicted_price_usd"]
    assert price_mansion >= price_shack, f"Mansion (${price_mansion:,.0f}) should cost at least as much as shack (${price_shack:,.0f})"