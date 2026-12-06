"""
Training Pipeline:
Lädt Features aus Hopsworks Feature View, trainiert Modell
und speichert es in der Hopsworks Model Registry.
"""

import os

import hopsworks
import joblib
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

load_dotenv()

FEATURE_GROUP_NAME = "weather_features"
FEATURE_GROUP_VERSION = 4
FEATURE_VIEW_NAME = "weather_training_view"
FEATURE_VIEW_VERSION = 4
MODEL_NAME = "rain_predictor"
MODEL_VERSION = 3


def load_training_data_from_feature_store():
    """
    Lädt Daten über eine Feature View aus dem Hopsworks Feature Store.
    Erstellt die Feature View falls sie noch nicht existiert.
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

    # Feature Group laden
    fg = fs.get_feature_group(
        name=FEATURE_GROUP_NAME, version=FEATURE_GROUP_VERSION
    )
    if fg is None:
        raise RuntimeError(
            f"Feature Group {FEATURE_GROUP_NAME} v{FEATURE_GROUP_VERSION} nicht gefunden. "
            "Bitte zuerst die Feature Pipeline ausführen."
        )

    # Feature View erstellen oder laden
    fv = fs.get_feature_view(
        name=FEATURE_VIEW_NAME, version=FEATURE_VIEW_VERSION
    )
    if fv is None:
        print(f"   Erstelle neue Feature View: {FEATURE_VIEW_NAME}")
        query = fg.select(["humidity_24h_avg", "cloud_cover_rt", "rain_next_2h"])
        fv = fs.create_feature_view(
            name=FEATURE_VIEW_NAME,
            version=FEATURE_VIEW_VERSION,
            query=query,
            description="Training View für Regen-2h-Vorhersage",
        )
    else:
        print(f"   Bestehende Feature View gefunden: {FEATURE_VIEW_NAME}")

    # Training Dataset erstellen (als Pandas DataFrame)
    print("   Lade Training Dataset aus Feature View...")
    X_df, y_df = fv.training_data(description="Initial training dataset")

    # Zusammenführen für einfachere Handhabung
    df = pd.concat([X_df, y_df], axis=1)
    df = df.dropna()

    return df, fv


def temporal_train_test_split(df, test_size=0.2):
    """
    Zeitbasierter Split: die ältesten Daten trainieren, die neuesten testen.
    Verhindert Data Leakage bei Zeitreihen.
    """
    # Daten sind bereits chronologisch sortiert (Feature View liefert sie so)
    df = df.reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_size))

    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    feature_cols = ["humidity_24h_avg", "cloud_cover_rt"]
    X_train = train_df[feature_cols]
    y_train = train_df["rain_next_2h"]
    X_test = test_df[feature_cols]
    y_test = test_df["rain_next_2h"]

    print(f"   Train: {len(X_train)} Zeilen (ältere Daten)")
    print(f"   Test:  {len(X_test)} Zeilen (neuere Daten)")

    return X_train, X_test, y_train, y_test


def train_model(X_train, X_test, y_train, y_test):
    """Trainiert einen RandomForestClassifier."""
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    return clf, metrics


def save_model_to_registry(clf, metrics):
    """
    Speichert Modell lokal und in der Hopsworks Model Registry.
    """
    # Lokale Sicherung (zulässig für das Modell)
    os.makedirs("models", exist_ok=True)
    local_path = "models/rain_predictor.pkl"
    joblib.dump(clf, local_path)
    print(f"   Modell lokal gespeichert: {local_path}")

    # In Hopsworks Model Registry hochladen
    print("   Lade Modell in Hopsworks Model Registry...")
    project_name = os.getenv("HOPSWORKS_PROJECT_NAME", "wetter-prediction")
    api_key = os.getenv("HOPSWORKS_API_KEY")
    project = hopsworks.login(api_key_value=api_key, project=project_name)
    model_registry = project.get_model_registry()
    model = model_registry.sklearn.create_model(
        name=MODEL_NAME,
        version=MODEL_VERSION,
        metrics={"f1": metrics["f1"]},
        description="RandomForest für Regenvorhersage (2h)",
        input_example=[50.0, 75.0],  # Beispiel: humidity_24h_avg, cloud_cover_rt
        model_schema=None,
    )
    model.save(local_path)
    print("   Modell in Registry hochgeladen.")

    return model


if __name__ == "__main__":
    print("=== Training Pipeline ===")
    print("Lädt Features aus Hopsworks Feature View, trainiert Modell,")
    print("speichert Modell in Hopsworks Model Registry.")
    print()

    print("1. Training-Daten aus Feature Store laden...")
    df, fv = load_training_data_from_feature_store()
    print(f"   {len(df)} Zeilen geladen")

    print("\n2. Zeitbasierter Train-Test-Split...")
    X_train, X_test, y_train, y_test = temporal_train_test_split(df)

    print("\n3. Modell trainieren...")
    clf, metrics = train_model(X_train, X_test, y_train, y_test)

    print("\n4. Metriken (Testset):")
    for metric, value in metrics.items():
        print(f"   {metric}: {value:.4f}")

    print("\n5. Modell speichern...")
    save_model_to_registry(clf, metrics)

    print("\n=== Training Pipeline abgeschlossen ===")
