import json
import logging
from pathlib import Path
import wandb

# ---------------- LOGGER SETUP ----------------
logger = logging.getLogger("register_model")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

formatter = logging.Formatter(
    fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
handler.setFormatter(formatter)
logger.addHandler(handler)


# ---------------- UTILS ----------------
def load_model_information(file_path: Path) -> dict:
    if not file_path.exists():
        raise FileNotFoundError(f"Run info file not found: {file_path}")
    with open(file_path, "r") as f:
        return json.load(f)


# ---------------- MAIN ----------------
if __name__ == "__main__":
    root_path = Path(__file__).parent.parent.parent
    run_info_path = root_path / "run_information.json"

    # load run info saved by model_evaluation.py
    run_info = load_model_information(run_info_path)

    run_id = run_info["run_id"]
    artifact_path = run_info["artifact_path"]
    model_name = run_info["model_name"]

    logger.info(f"Using run_id: {run_id}")
    logger.info(f"Using model_name: {model_name}")
    logger.info(f"Using artifact_path: {artifact_path}")

    # connect to Weights & Biases API
    api = wandb.Api()

    # fetch the logged model artifact and promote it to "staging" via alias
    artifact = api.artifact(artifact_path, type="model")
    if "staging" not in artifact.aliases:
        artifact.aliases.append("staging")
        artifact.save()

    logger.info(
        f"Model artifact '{artifact.name}' (version {artifact.version}) "
        "successfully tagged with alias 'staging' in Weights & Biases!"
    )