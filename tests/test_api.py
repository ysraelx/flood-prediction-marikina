# tests/test_api.py
# Needs the dashboard models (python scripts\build_dashboard_models.py) and
# httpx (pip install httpx). RUN: pytest tests\test_api.py
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pytest

MANIFEST = os.path.join('models', 'rf', 'dashboard_m2', 'manifest.json')
pytestmark = pytest.mark.skipif(not os.path.exists(MANIFEST),
                                reason="dashboard models not built yet")

CLASSES = {'Normal', 'Alert', 'Critical'}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from src.api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200
    j = r.json()
    assert j['models_loaded'] == j['expected_models'] == 21
    assert j['design']['pca_components'] == 5
    assert j['design']['critical_threshold_tau'] == 0.45
    assert j['last_prediction_sweep'] is not None


def test_latest_shape_and_values(client):
    j = client.get('/latest').json()
    assert j['count'] == len(j['predictions'])
    assert j['count'] > 0
    stations = {p['station'] for p in j['predictions']}
    assert stations <= {'Sto Nino', 'Tumana Bridge', 'Rodriguez', 'Nangka',
                        'San Mateo-1', 'Montalban', 'Burgos'}
    for p in j['predictions']:
        assert p['risk_class'] in CLASSES
        pr = p['probabilities']
        assert abs(sum(pr.values()) - 1.0) < 0.01
        assert 0.0 <= p['hotspot_severity_score'] <= 2.0
        assert p['model'] == 'M2'
        assert isinstance(p['is_stale'], bool)


def test_decision_rule_uses_tau_045(client):
    for p in client.get('/latest').json()['predictions']:
        pr = p['probabilities']
        if abs(pr['Critical'] - 0.45) < 0.0006:
            continue                       # rounding to 4 decimals may hide the edge
        if pr['Critical'] >= 0.45:
            assert p['risk_class'] == 'Critical'
        else:
            assert p['risk_class'] == ('Alert' if pr['Alert'] > pr['Normal'] else 'Normal')


def test_severity_score_formula(client):
    for p in client.get('/latest').json()['predictions']:
        pr = p['probabilities']
        assert abs(p['hotspot_severity_score'] - (pr['Alert'] + 2 * pr['Critical'])) < 0.001


def test_replay_returns_predictions(client):
    r = client.get('/replay', params={'as_of': '2025-10-01 12:00'})
    assert r.status_code == 200
    j = r.json()
    assert j['mode'] == 'replay'
    assert j['count'] > 0
    assert j['data_as_of'].startswith('2025-10-01T12:00')


def test_replay_bad_time_is_400(client):
    assert client.get('/replay', params={'as_of': 'not a time'}).status_code == 400


def test_predict_bad_inputs(client):
    assert client.post('/predict', json={'station': 'Nowhere', 'horizon': 1}).status_code == 400
    assert client.post('/predict', json={'station': 'Burgos', 'horizon': 2}).status_code == 400


def test_predict_one_station(client):
    r = client.post('/predict', json={'station': 'Burgos', 'horizon': 3})
    assert r.status_code == 200
    j = r.json()
    assert j['station'] == 'Burgos' and j['horizon'] == 3
    assert j['evaluated'] is True


def test_excluded_station_is_labeled(client):
    r = client.post('/predict', json={'station': 'Nangka', 'horizon': 1})
    if r.status_code == 200:
        assert r.json()['evaluated'] is False