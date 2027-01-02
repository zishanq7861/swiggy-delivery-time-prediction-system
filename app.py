from fastapi import FastAPI, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Union
from sklearn.pipeline import Pipeline
import uvicorn
import pandas as pd
import json
import joblib
import os
from sklearn import set_config
from scripts.data_clean_utils import perform_data_cleaning

# set the output as pandas
set_config(transform_output='pandas')


class Data(BaseModel):  
    ID: str
    Delivery_person_ID: str
    Delivery_person_Age: Union[int, float, str]
    Delivery_person_Ratings: Union[float, int, str]
    Restaurant_latitude: float
    Restaurant_longitude: float
    Delivery_location_latitude: float
    Delivery_location_longitude: float
    Order_Date: str
    Time_Orderd: str
    Time_Order_picked: str
    Weatherconditions: str
    Road_traffic_density: str
    Vehicle_condition: Union[int, str]
    Type_of_order: str
    Type_of_vehicle: str
    multiple_deliveries: Union[int, float, str]
    Festival: str
    City: str


def load_model_information(file_path):
    with open(file_path) as f:
        run_info = json.load(f)
    return run_info


def load_transformer(transformer_path):
    return joblib.load(transformer_path)


# columns to preprocess in data
num_cols = ["age", "ratings", "pickup_time_minutes", "distance"]

nominal_cat_cols = [
    'weather',
    'type_of_order',
    'type_of_vehicle',
    "festival",
    "city_type",
    "is_weekend",
    "order_time_of_day"
]

ordinal_cat_cols = ["traffic", "distance_type"]

# load model metadata (if run_information.json exists)
if os.path.exists("run_information.json"):
    model_name = load_model_information("run_information.json").get('model_name', 'stacking_regressor')
else:
    model_name = "stacking_regressor"

stage = "Production"

model_path = "models/lgbm_model.joblib"
model = joblib.load(model_path)
print(f"Model loaded successfully from {model_path}. Server is starting...")

# load the preprocessor and power transformer
preprocessor = load_transformer("models/preprocessor.joblib")
power_transformer = load_transformer("models/power_transformer.joblib")

# build the model pipeline
model_pipe = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('regressor', model)
])

# create the app
app = FastAPI()

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Templates setup
templates = Jinja2Templates(directory="templates")


# create the home endpoint
@app.get(path="/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={
            "model_name": model_name,
            "stage": stage
        }
    )


# create the predict endpoint
@app.post(path="/predict")
def do_predictions(data: Data):
    # validate time order (pickup cannot be before order time)
    try:
        t_order = pd.to_datetime(data.Time_Orderd, format="%H:%M:%S")
        t_picked = pd.to_datetime(data.Time_Order_picked, format="%H:%M:%S")
        diff_minutes = (t_picked - t_order).total_seconds() / 60
        # Handle midnight rollover (e.g., ordered 23:50:00, picked 00:10:00)
        if diff_minutes < -720:
            diff_minutes += 1440
        if diff_minutes < 0:
            raise HTTPException(
                status_code=400,
                detail="Pickup time cannot be earlier than order time."
            )
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid time format. Use HH:MM:SS (e.g. 19:00:00)."
        )

    pred_data = pd.DataFrame(
        {
            'ID': data.ID,
            'Delivery_person_ID': data.Delivery_person_ID,
            'Delivery_person_Age': str(data.Delivery_person_Age),
            'Delivery_person_Ratings': str(data.Delivery_person_Ratings),
            'Restaurant_latitude': data.Restaurant_latitude,
            'Restaurant_longitude': data.Restaurant_longitude,
            'Delivery_location_latitude': data.Delivery_location_latitude,
            'Delivery_location_longitude': data.Delivery_location_longitude,
            'Order_Date': data.Order_Date,
            'Time_Orderd': data.Time_Orderd,
            'Time_Order_picked': data.Time_Order_picked,
            'Weatherconditions': data.Weatherconditions,
            'Road_traffic_density': data.Road_traffic_density,
            'Vehicle_condition': int(data.Vehicle_condition),
            'Type_of_order': data.Type_of_order,
            'Type_of_vehicle': data.Type_of_vehicle,
            'multiple_deliveries': str(data.multiple_deliveries),
            'Festival': data.Festival,
            'City': data.City
        }, index=[0]
    )
    # clean the raw input data
    cleaned_data = perform_data_cleaning(pred_data)

    # guard against empty dataframe if inputs are out of valid range
    if cleaned_data.empty:
        raise HTTPException(
            status_code=400,
            detail="Invalid input values (e.g. restaurant and customer coordinates are too far apart)."
        )

    # get the predictions and convert back to actual minutes
    pred_transformed = model_pipe.predict(cleaned_data)
    predictions = power_transformer.inverse_transform(pred_transformed.reshape(-1, 1)).ravel()[0]

    return float(predictions)


if __name__ == "__main__":
    uvicorn.run(app="app:app", host="0.0.0.0", port=8000)