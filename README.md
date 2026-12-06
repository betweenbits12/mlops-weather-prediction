# Wettervorhersage MLOps Pipeline

## Projektübersicht

Dieses Repository enthält eine MLOps-Pipeline zur Vorhersage von Niederschlag in den
nächsten 2 Stunden. Die Pipeline implementiert die FTI-Architektur (Feature, Training,
Inference) mit dem **Hopsworks Feature Store** und der **Hopsworks Model Registry**.

**Anwendungsfall:** "Muss ich einen Schirm einpacken?"
Das Modell gibt die Wahrscheinlichkeit für Regen in 2 Stunden aus.

---

## Technologien

| Komponente | Technologie |
|------------|-------------|
| Datenquelle | [Open-Meteo Weather API](https://open-meteo.com/) |
| Feature Store | [Hopsworks](https://www.hopsworks.ai/) |
| Model Registry | Hopsworks Model Registry |
| ML-Framework | scikit-learn |
| API/HTTP | requests |

---

## Features

| Feature | Typ | Quelle | Beschreibung |
|---------|-----|--------|--------------|
| `humidity_24h_avg` | Aggregiert (Batch/NRT) | Feature Store (Hopsworks) | Durchschnittliche Luftfeuchtigkeit der letzten 24 Stunden |
| `cloud_cover_rt` | Real-Time (RT) | Open-Meteo API (live) | Aktueller Bewölkungsgrad in % |

**Label:** `rain_next_2h` — Hat es in den nächsten 2 Stunden geregnet? (Ja/Nein)

---

## Modell

- **Algorithmus:** `RandomForestClassifier`
- **Begründung:** Gut für tabellarische Daten, robust gegen Ausreisser, benötigt
  wenig Hyperparameter-Tuning.
- **Evaluation:** Accuracy, Precision, Recall, F1-Score

---

## Architektur (FTI)

### 1. Feature Pipeline (`feature_pipeline.py`)

1. Holt historische Wetterdaten von Open-Meteo API
   - `past_days=14` + `forecast_days=1`
   - Begrenzt auf aktuelle Zeit (keine weit in der Zukunft liegenden Prognosen)
2. Berechnet Features:
   - `humidity_24h_avg`: 24h-Rolling-Average der Luftfeuchtigkeit
   - `cloud_cover_rt`: Aktueller Bewölkungsgrad
3. Berechnet Label:
   - `rain_next_2h`: Regen in den nächsten 2h (> 0 mm)?
4. Bereinigt Daten:
   - Entfernt Zeilen mit NaN-Labels (letzte 2 Zeilen durch shift)
5. Speichert in Hopsworks:
   - Erstellt Feature Group mit Primary Key `time` und Event Time `time`
   - Fügt Features und Label in die Feature Group ein

### 2. Training Pipeline (`training_pipeline.py`)

1. Lädt Feature Group aus Hopsworks
2. Erstellt Feature View mit Query über alle Features + Label
3. Erstellt Training Dataset aus der Feature View
4. Führt zeitbasierten Train-Test-Split durch (80/20)
   - **Wichtig:** Kein zufälliger Split, sondern chronologisch.
   - Verhindert Data Leakage bei Zeitreihen.
5. Trainiert `RandomForestClassifier`
6. Speichert Modell:
   - Lokal als `joblib`-Datei (zulässig für das Modell)
   - In Hopsworks Model Registry (zentral, versioniert)

### 3. Inference Pipeline (`inference_pipeline.py`)

1. Lädt **aggregierte Features** aus der Feature Group (neueste verfügbare Stunde)
   - `humidity_24h_avg` kommt aus dem Hopsworks Feature Store
   - Liest direkt aus der Feature Group, sortiert nach Zeit und nimmt die neueste Zeile
2. Holt **RT-Feature** live von der Open-Meteo API
   - `cloud_cover_rt` wird in Echtzeit abgefragt
3. Lädt Modell aus Hopsworks Model Registry
4. Führt Prediction für die aktuelle Stunde durch

---

## Installation

### Voraussetzungen

- **Python 3.12 oder 3.13** (nicht 3.14!)
- Hopsworks Account (kostenlos auf [hopsworks.ai](https://www.hopsworks.ai/))
- Hopsworks API-Key (im Dashboard unter Settings → API Keys erstellen)

### Schritte

```bash
# 1. Repository klonen
git clone https://github.com/betweenbits12/mlops-weather-prediction.git
cd mlops-weather-prediction

# 2. Virtuelle Umgebung erstellen (Python 3.12 oder 3.13)
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate

# 3. Abhängigkeiten installieren
pip install -r requirements.txt

# 4. Umgebungsvariablen konfigurieren
cp .env.example .env
# .env bearbeiten und HOPSWORKS_API_KEY eintragen
```

---

## Ausführung

Die drei Pipelines müssen **nacheinander** ausgeführt werden:

```bash
# 1. Features erstellen und in Hopsworks speichern
python feature_pipeline.py

# 2. Modell trainieren und in Registry speichern
python training_pipeline.py

# 3. Vorhersage mit FTI-Architektur durchführen
python inference_pipeline.py
```

Alternativ in einem Durchlauf:

```bash
python feature_pipeline.py && python training_pipeline.py && python inference_pipeline.py
```

---

## Sicherheit

- Die Datei `.env` enthält den Hopsworks API-Key und ist **nicht** im Repository enthalten.
- `.env` steht in `.gitignore` und wird nie eingecheckt.
- Stattdessen liegt `.env.example` im Repo (ohne echte Werte).
- Falls du einen API-Key versehentlich eingecheckt hast:
  1. Lösche den Key in Hopsworks und erstelle einen neuen
  2. Entferne die `.env` aus dem Git-Index: `git rm --cached .env`
  3. Committe die Änderung und force-pushe (oder rotiere den Key)

---

## Reflexion und Limitationen

### Umgesetzt
- Saubere FTI-Architektur mit Hopsworks Feature Store und Model Registry
- Zeitbasierter Train-Test-Split (kein Data Leakage)
- Korrekte Trennung von Batch-Features (Feature Store) und RT-Features (API)
- Datenbereinigung: Keine Zukunftsdaten im Training, keine NaN-Labels

### Bekannte Limitationen
- **Modellperformance:** Der Fokus lag auf der Architektur, nicht auf der
  Modellgüte. Komplexere Modelle oder Feature Engineering könnten die
  Vorhersagequalität verbessern.
- **Zeitreihen-Split:** Der zeitliche Split ist simpel (80/20).
  Fortgeschrittenere Methoden (z. B. Walk-Forward Validation) wären für
  Produktivsysteme besser geeignet.
- **Online Feature Store:** Die Feature Group ist online-enabled, aber die
  Inference liest aktuell über `fg.read()` (Offline-Zugriff). Für sehr
  latenzkritische Echtzeitanwendungen könnte stattdessen der Online-Feature
  Store mit `fg.get_feature_vectors()` genutzt werden (erfordert konkrete PK-Werte).
- **API-Abhängigkeit:** Die Inferenz benötigt eine Live-Verbindung zur
  Open-Meteo API für das RT-Feature. Bei Ausfall fällt die Inferenz zurück.
- **Stationarität:** Das Modell wurde auf Daten eines Standorts (Zürich)
  trainiert. Für andere Standorte müsste das Modell neu trainiert werden.
- **Hopsworks Client/Backend Version:** Die Konsole zeigt die Warnung
  `installed hopsworks client version 4.8.8 may not be compatible with connected
  Hopsworks backend version 5.2.5`. Hopsworks 5.2 erfordert lokal die Delta/HDFS-
  Bibliotheken, die auf Windows nicht lauffähig sind. Mit Version 4.8.8
  funktionieren alle Pipelines trotz der Warnung vollständig.
  Der Versions-Mismatch beeinträchtigt weder Feature Store noch Model Registry.

---

## Autor

Maya Richter — CAS AI Operations, FHNW
