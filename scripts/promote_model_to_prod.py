import json
from pathlib import Path
import wandb


def load_model_information(file_path: Path):
    with open(file_path) as f:
        run_info = json.load(f)
    return run_info


if __name__ == "__main__":
    # set the root path
    root_path = Path(__file__).parent.parent
    run_info = load_model_information(root_path / "run_information.json")

    artifact_path = run_info["artifact_path"]
    model_name = run_info["model_name"]

    # replace ":latest" with ":staging" to fetch the staged model
    base_path = artifact_path.split(":")[0]
    staging_artifact_path = f"{base_path}:staging"

    api = wandb.Api()

    # fetch the latest model artifact in staging
    artifact = api.artifact(staging_artifact_path, type="model")

    # promote it to "production" via alias
    if "production" not in artifact.aliases:
        artifact.aliases.append("production")
        artifact.save()

    print(
        f"Model '{model_name}' (version {artifact.version}) "
        "successfully promoted from 'staging' to 'production' in Weights & Biases!"
    )