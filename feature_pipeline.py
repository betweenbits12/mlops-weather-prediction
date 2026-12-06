"""
Feature Pipeline:
Holt Wetterdaten von Open-Meteo, berechnet Features und Label,
und speichert sie im Hopsworks Feature Store (Feature Group).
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


def fetch_weather_data():
    """
    Holt historische und kurzfristige Forecast-Daten von Open-Meteo.
    Wichtig: forecast_days=1 begrenzt die Zukunftsdaten auf 1 Tag,
    um Prognose-Anteil im Training zu minimieren.
    """
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "cloud_cover",
        ],
        "past_days": 14,
        "forecast_days": 1,
    }

    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    df = pd.DataFrame({
        "time": pd.to_datetime(data["hourly"]["time"]),
        "temperature": data["hourly"]["temperature_2m"],
        "humidity": data["hourly"]["relative_humidity_2m"],
        "precipitation": data["hourly"]["precipitation"],
        "cloud_cover": data["hourly"]["cloud_cover"],
    })

    return df


def filter_to_past_and_present(df):
    """
    Entfernt zukünftige Stunden, die noch keine Ground-Truth haben.
    Open-Meteo liefert ohne Filter auch Stunden weit in die Zukunft.
    """
    now = pd.Timestamp.now().tz_localize(None)
    # Stunden, die bereits begonnen haben oder aktuell sind
    df = df[df["time"] <= now].copy()
    return df


def engineer_features(df):
    """
    Berechnet aggregierte und RT-Features sowie das Label.
    """
    df = df.sort_values("time").reset_index(drop=True)

    # Aggregiertes Feature: 24h-Durchschnitt der Luftfeuchtigkeit
    df["humidity_24h_avg"] = (
        df["humidity"].rolling(window=24, min_periods=1).mean()
    )

    # RT-Feature: Aktueller Bewölkungsgrad (wie in API geliefert)
    df["cloud_cover_rt"] = df["cloud_cover"]

    # Label: Regen in den nächsten 2 Stunden (> 0 mm)?
    # WICHTIG: Keine .astype(int) hier, sonst werden NaN-Werte zu 0!
    df["rain_next_2h"] = (
        (df["precipitation"].shift(-1) > 0)
        | (df["precipitation"].shift(-2) > 0)
    )

    return df


def clean_data(df):
    """
    Entfernt Zeilen ohne gültiges Label.
    Die letzten beiden Zeilen haben NaN in rain_next_2h wegen shift(-2).
    Erst .dropna(), dann .astype(int) — sonst werden NaN zu 0!
    """
    before = len(df)
    df = df.dropna(subset=["rain_next_2h", "humidity_24h_avg"])
    after = len(df)
    print(f"   Bereinigung: {before} -> {after} Zeilen (NaN-Labels entfernt)")
    # Erst jetzt zu int konvertieren, nachdem NaN-Zeilen entfernt sind
    df["rain_next_2h"] = df["rain_next_2h"].astype(int)
    return df.reset_index(drop=True)


def save_to_feature_store(df):
    """
    Verbindet sich mit Hopsworks, erstellt/lädt eine Feature Group
    und fügt die Daten ein.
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

    feature_group_name = "weather_features"
    version = 4

    # Spalten für die Feature Group (ohne Rohdaten, nur Features + Label)
    feature_cols = ["time", "humidity_24h_avg", "cloud_cover_rt", "rain_next_2h"]
    df_fg = df[feature_cols].copy()

    fg = fs.get_feature_group(name=feature_group_name, version=version)
    if fg is None:
        print(f"   Erstelle neue Feature Group: {feature_group_name}")
        fg = fs.create_feature_group(
            name=feature_group_name,
            version=version,
            description="Wetter-Features für Regenvorhersage (2h)",
            primary_key=["time"],
            event_time="time",
            online_enabled=True,
        )
    else:
        print(f"   Bestehende Feature Group gefunden: {feature_group_name}")

    print(f"   Füge {len(df_fg)} Zeilen in Feature Group ein...")
    fg.insert(df_fg, write_options={"wait_for_job": True})
    print("   Einfügen abgeschlossen.")

    return fg


if __name__ == "__main__":
    print("=== Feature Pipeline ===")
    print(f"Zeitstempel: {datetime.now().isoformat()}")
    print()

    print("1. Wetterdaten von Open-Meteo abrufen...")
    df_raw = fetch_weather_data()
    print(f"   {len(df_raw)} Zeilen roh geladen")

    print("2. Auf Vergangenheit + Gegenwart filtern...")
    df_filtered = filter_to_past_and_present(df_raw)
    print(f"   {len(df_filtered)} Zeilen nach Zeitfilter")

    print("3. Features und Label berechnen...")
    df_features = engineer_features(df_filtered)
    print("   - humidity_24h_avg (24h Mittel, aggregiert)")
    print("   - cloud_cover_rt (aktuell, RT)")
    print("   - rain_next_2h (Label)")

    print("4. Daten bereinigen...")
    df_clean = clean_data(df_features)

    print("5. In Hopsworks Feature Store speichern...")
    fg = save_to_feature_store(df_clean)

    print()
    print("=== Feature Pipeline abgeschlossen ===")
    print(f"Zeitraum: {df_clean['time'].min()} bis {df_clean['time'].max()}")
    print(f"Gesamtzeilen: {len(df_clean)}")
    print(f"Regen-Stunden: {df_clean['rain_next_2h'].sum()}")
