import pandas as pd
import joblib
import logging
import wandb
import json
from pathlib import Path
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score

TARGET = "time_taken"

# create logger
logger = logging.getLogger("model_evaluation")
logger.setLevel(logging.INFO)

# console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

# add handler to logger
logger.addHandler(handler)

# create a formatter
formatter = logging.Formatter(fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)


def load_data(data_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        logger.error("The file to load does not exist")
        raise
    return df


def make_X_and_y(data: pd.DataFrame, target_column: str):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    return X, y


def load_model(model_path: Path):
    return joblib.load(model_path)


def save_model_info(save_json_path, run_id, artifact_path, model_name):
    info_dict = {
        "run_id": run_id,
        "artifact_path": artifact_path,
        "model_name": model_name
    }
    with open(save_json_path, "w") as f:
        json.dump(info_dict, f, indent=4)


if __name__ == "__main__":
    # root path
    root_path = Path(__file__).parent.parent.parent
    # train and test data paths
    train_data_path = root_path / "data" / "processed" / "train_trans.csv"
    test_data_path = root_path / "data" / "processed" / "test_trans.csv"
    # model path
    model_path = root_path / "models" / "model.joblib"

    # load the training and test data
    train_data = load_data(train_data_path)
    logger.info("Train data loaded successfully")
    test_data = load_data(test_data_path)
    logger.info("Test data loaded successfully")

    # split the train and test data
    X_train, y_train = make_X_and_y(train_data, TARGET)
    X_test, y_test = make_X_and_y(test_data, TARGET)
    logger.info("Data split completed")

    # load the model
    model = load_model(model_path)
    logger.info("Model loaded successfully")

    # get the predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    logger.info("Prediction on data complete")

    # calculate train and test MAE
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    logger.info("Error calculated")

    # calculate R2 scores
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    logger.info("R2 score calculated")

    # calculate cross-validation scores
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )
    logger.info("Cross-validation complete")

    mean_cv_score = -(cv_scores.mean())

    # initialize Weights & Biases run
    run = wandb.init(
        project="swiggy-delivery-time-prediction",
        name="dvc-pipeline-eval",
        tags=["Food Delivery Time Regressor", "DVC Pipeline"],
        config=model.get_params()
    )

    # log metrics
    metrics = {
        "train_mae": train_mae,
        "test_mae": test_mae,
        "train_r2": train_r2,
        "test_r2": test_r2,
        "mean_cv_score": mean_cv_score,
    }
    for num, score in enumerate(-cv_scores):
        metrics[f"CV {num}"] = score

    wandb.log(metrics)
    logger.info("Metrics logged to Weights & Biases")

    # log model and preprocessor artifacts
    artifact = wandb.Artifact("delivery_time_pred_model", type="model")
    for file_name in [
        "model.joblib",
        "stacking_regressor.joblib",
        "power_transformer.joblib",
        "preprocessor.joblib"
    ]:
        file_path = root_path / "models" / file_name
        if file_path.exists():
            artifact.add_file(str(file_path))

    run.log_artifact(artifact)
    logger.info("Model artifacts logged to Weights & Biases")

    run_id = run.id
    artifact_uri = f"{run.entity}/{run.project}/delivery_time_pred_model:latest"
    model_name = "delivery_time_pred_model"

    # save the model info
    save_json_path = root_path / "run_information.json"
    save_model_info(
        save_json_path=save_json_path,
        run_id=run_id,
        artifact_path=artifact_uri,
        model_name=model_name
    )
    logger.info("Model information saved")

    wandb.finish()