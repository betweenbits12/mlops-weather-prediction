"""
Inference Pipeline:
Lädt aggregierte Features aus Hopsworks Feature Group,
holt RT-Feature (Bewölkung) live von der Open-Meteo API,
lädt Modell aus Hopsworks Model Registry und führt Prediction durch.
"""

import os
from datetime import datetime

import hopsworks
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://api.open-meteo.com/v1/forecast"
LAT, LON = 47.4, 8.5

FEATURE_VIEW_NAME = "weather_training_view"
FEATURE_VIEW_VERSION = 4
MODEL_NAME = "rain_predictor"
MODEL_VERSION = 3


def get_aggregated_features_from_store():
    """
    Lädt die neuesten aggregierten Features (humidity_24h_avg)
    aus dem Hopsworks Feature Store über die Feature Group.

    Wir lesen die Feature Group direkt (statt Feature View mit get_feature_vectors),
    da Hopsworks get_feature_vectors konkrete Primary Key Werte erwartet
    und nicht "latest" unterstützt.
    """
    project_name = os.getenv("HOPSWORKS_PROJECT_NAME", "wetter-prediction")
    api_key = os.getenv("HOPSWORKS_API_KEY")

    if not api_key:
        raise ValueError(
            "HOPSWORKS_API_KEY nicht gesetzt. "
            "Bitte .env.example kopieren und ausfüllen."
        )

    print("   Verbindung zu Hopsworks...")
    project = hopsworks.login(api_key_value=api_key, project=project_name)
    fs = project.get_feature_store()

    # Feature Group laden (direkt, nicht über Feature View)
    print("   Lade neueste aggregierte Features...")
    fg = fs.get_feature_group(name="weather_features", version=4)

    # Alle Daten aus der Feature Group lesen
    df = fg.read()

    if df.empty:
        raise RuntimeError("Keine Features im Feature Store gefunden.")

    # Nach Zeit sortieren und neuesten nehmen
    df = df.sort_values("time").reset_index(drop=True)
    latest = df.iloc[-1].copy()

    humidity_24h_avg = float(latest["humidity_24h_avg"])
    print(f"   humidity_24h_avg (Feature Store): {humidity_24h_avg:.2f}")
    print(f"   Zeitstempel: {latest['time']}")

    return humidity_24h_avg


def get_rt_feature_from_api():
    """
    Holt das RT-Feature (aktuelle Bewölkung) live von Open-Meteo.
    Verwendet forecast_days=1 um nur aktuelle/nächste Stunde zu erhalten.
    """
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": ["cloud_cover"],
        "forecast_days": 1,
        "past_days": 0,
    }

    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    times = pd.to_datetime(data["hourly"]["time"])
    cloud_cover = data["hourly"]["cloud_cover"]
    df = pd.DataFrame({"time": times, "cloud_cover": cloud_cover})

    # Aktuelle Stunde finden (oder nächste verfügbare)
    now = pd.Timestamp.now().floor("h").tz_localize(None)
    df["time"] = df["time"].dt.tz_localize(None)

    # Finde die Zeile, die der aktuellen Stunde am nächsten ist
    df["diff"] = (df["time"] - now).abs()
    closest = df.loc[df["diff"].idxmin()]

    cloud_cover_rt = float(closest["cloud_cover"])
    print(f"   cloud_cover_rt (Live API): {cloud_cover_rt:.1f}%")
    print(f"   Zeitstempel: {closest['time']}")

    return cloud_cover_rt


def load_model_from_registry():
    """Lädt Modell aus Hopsworks Model Registry."""
    project_name = os.getenv("HOPSWORKS_PROJECT_NAME", "wetter-prediction")
    api_key = os.getenv("HOPSWORKS_API_KEY")

    print("   Lade Modell aus Model Registry...")
    project = hopsworks.login(api_key_value=api_key, project=project_name)
    model_registry = project.get_model_registry()

    model = model_registry.get_model(name=MODEL_NAME, version=MODEL_VERSION)

    # Herunterladen
    model_dir = model.download()
    model_path = os.path.join(model_dir, "rain_predictor.pkl")

    import joblib

    clf = joblib.load(model_path)
    print("   Modell geladen.")
    return clf


def run_inference():
    """Führt die Inference durch."""
    print("1. Aggregierte Features aus Feature Store laden...")
    humidity_24h_avg = get_aggregated_features_from_store()

    print("\n2. RT-Feature (Bewölkung) live von API holen...")
    cloud_cover_rt = get_rt_feature_from_api()

    print("\n3. Modell aus Registry laden...")
    clf = load_model_from_registry()

    # Feature-Vektor für Prediction
    X = pd.DataFrame({
        "humidity_24h_avg": [humidity_24h_avg],
        "cloud_cover_rt": [cloud_cover_rt],
    })

    print("\n4. Prediction durchführen...")
    pred = clf.predict(X)[0]
    prob = clf.predict_proba(X)[0]

    print(f"\n{'='*50}")
    print(f"  Regen in den nächsten 2 Stunden: {'JA' if pred else 'NEIN'}")
    print(f"  Wahrscheinlichkeit Kein Regen: {prob[0]:.1%}")
    print(f"  Wahrscheinlichkeit Regen:      {prob[1]:.1%}")
    print(f"{'='*50}")

    return pred, prob


if __name__ == "__main__":
    print("=== Inference Pipeline ===")
    print(f"Zeitstempel: {datetime.now().isoformat()}")
    print("Aggregierte Features kommen aus Feature Store.")
    print("RT-Feature (cloud_cover) kommt live von Open-Meteo API.")
    print()

    try:
        run_inference()
    except Exception as e:
        print(f"\nFehler: {e}")
        raise

    print("\n=== Inference Pipeline abgeschlossen ===")
