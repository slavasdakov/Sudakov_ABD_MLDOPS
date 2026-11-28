def _payload():
    return {
        "latitude": 51.5121,
        "longitude": -0.15483,
        "accommodates": 5,
        "bathrooms": 2.0,
        "bedrooms": 2.0,
        "beds": 2.0,
        "minimum_nights": 2.0,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }


def test_predict_ok(client):
    r = client.post("/predict", json=_payload())
    assert r.status_code == 200
    assert "price" in r.json()


def test_predict_missing_field_422(client):
    payload = _payload()
    payload.pop("accommodates")
    assert client.post("/predict", json=payload).status_code == 422