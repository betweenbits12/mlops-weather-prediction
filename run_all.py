"""
Orchestrator: Führt Feature, Training und Inference Pipeline nacheinander aus.
"""

import subprocess
import sys


def run_step(script_name, description):
    """Führt ein Python-Skript aus und bricht bei Fehler ab."""
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"  Skript: {script_name}")
    print(f"{'='*60}\n")

    result = subprocess.run([sys.executable, script_name], check=False)

    if result.returncode != 0:
        print(f"\n❌ Fehler in {script_name} (Exit Code: {result.returncode})")
        print("Pipeline abgebrochen.")
        sys.exit(result.returncode)

    print(f"\n✅ {script_name} erfolgreich abgeschlossen.\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  MLOps Pipeline: Feature → Training → Inference")
    print("=" * 60)

    run_step("feature_pipeline.py", "Schritt 1: Feature Pipeline")
    run_step("training_pipeline.py", "Schritt 2: Training Pipeline")
    run_step("inference_pipeline.py", "Schritt 3: Inference Pipeline")

    print("\n" + "=" * 60)
    print("  🎉 Alle Pipelines erfolgreich abgeschlossen!")
    print("=" * 60 + "\n")
