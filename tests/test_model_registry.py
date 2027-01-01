import pytest
import json
from pathlib import Path
import wandb


def load_model_information(file_path):
    with open(file_path) as f:
        run_info = json.load(f)
    return run_info


# set the root path
root_path = Path(__file__).parent.parent
run_info = load_model_information(root_path / "run_information.json")

artifact_path = run_info["artifact_path"]
model_name = run_info["model_name"]


@pytest.mark.parametrize(
    argnames="artifact_path, alias",
    argvalues=[(artifact_path, "staging")]
)
def test_load_model_from_registry(artifact_path, alias):
    api = wandb.Api()

    # replace ":latest" with the requested alias (e.g. ":staging")
    base_path = artifact_path.split(":")[0]
    tagged_artifact_path = f"{base_path}:{alias}"

    artifact = api.artifact(tagged_artifact_path, type="model")
    assert artifact is not None, f"No model found at alias '{alias}'"

    # verify the artifact can be downloaded
    artifact_dir = artifact.download()
    assert Path(artifact_dir).exists(), "Failed to download model artifact from W&B"

    print(
        f"The {model_name} model (version {artifact.version}, alias '{alias}') "
        "was loaded successfully from Weights & Biases"
    )