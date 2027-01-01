import pytest
import json
from pathlib import Path
from sklearn.pipeline import Pipeline
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error


def load_model_information(file_path):
    with open(file_path) as f:
        run_info = json.load(f)
    return run_info


def load_transformer(transformer_path):
    return joblib.load(transformer_path)


# set the root path
root_path = Path(__file__).parent.parent

# load model metadata (if run_information.json exists)
run_info_path = root_path / "run_information.json"
if run_info_path.exists():
    model_name = load_model_information(run_info_path).get("model_name", "delivery_time_pred_model")
else:
    model_name = "delivery_time_pred_model"

# load the trained model locally (no DagsHub/MLflow needed)
model_path = root_path / "models" / "model.joblib"
if not model_path.exists():
    model_path = root_path / "models" / "stacking_regressor.joblib"

model = joblib.load(model_path)

# load the preprocessor
preprocessor_path = root_path / "models" / "preprocessor.joblib"
preprocessor = load_transformer(preprocessor_path)

# build the model pipeline
model_pipe = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('regressor', model)
])

test_data_path = root_path / "data" / "interim" / "test.csv"


@pytest.mark.parametrize(
    argnames="model_pipe, test_data_path, threshold_error",
    argvalues=[(model_pipe, test_data_path, 5)]
)
def test_model_performance(model_pipe, test_data_path, threshold_error):
    # load test data
    df = pd.read_csv(test_data_path)

    # drop missing values
    df.dropna(inplace=True)

    # make X and y
    X = df.drop(columns=["time_taken"])
    y = df["time_taken"]

    # get the predictions
    y_pred = model_pipe.predict(X)

    # calculate the mean absolute error
    mean_error = mean_absolute_error(y, y_pred)

    # check for performance
    assert mean_error <= threshold_error, (
        f"The model does not pass the performance threshold of {threshold_error} minutes"
    )
    print("The avg error is", mean_error)
    print(f"The {model_name} model passed the performance test")