import json
from pathlib import Path
import wandb

run_info_path = Path(__file__).parent / "run_information.json"
with open(run_info_path) as f:
    run_info = json.load(f)

base_path = run_info["artifact_path"].split(":")[0]
api = wandb.Api()

for alias in ["staging", "production"]:
    try:
        artifact = api.artifact(f"{base_path}:{alias}", type="model")
        print(f"Name: {artifact.name}, Version: {artifact.version}, Alias: {alias}")
    except Exception as e:
        print(f"No model found for alias '{alias}': {e}")