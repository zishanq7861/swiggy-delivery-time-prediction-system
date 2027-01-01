# 🚚 Swiggy Delivery Time Prediction System
### End-to-End MLOps Project (DVC + MLflow + FastAPI + Docker + AWS)

## Project Overview
This project predicts **food delivery time** using Machine Learning and demonstrates a **complete end-to-end MLOps pipeline**.

The system covers:
- Data versioning and pipeline automation with **DVC**
- Local experiment tracking & model registry with **MLflow**
- Model serving via **FastAPI**
- Containerization using **Docker**
- Cloud deployment on **AWS (ECR, EC2, CodeDeploy)**
- CI/CD automation using **GitHub Actions**

This project is designed to be **scalable, reproducible, and production-ready**.

## Objective
To accurately predict food delivery time based on:
- Delivery partner attributes
- Order and vehicle details
- Traffic & weather conditions
- Distance and location features

---

## Model Performance
- **R² Score / Accuracy:** ~87%
- **Model:** Stacking Regressor
- **Evaluation Metrics:**
  - Mean Absolute Error (MAE)
  - R² Score
  - Cross-Validation MAE

---

## Tech Stack

| Category | Tools |
| :--- | :--- |
| Language | Python |
| ML | Scikit-learn |
| MLOps | DVC, MLflow |
| Experiment Tracking | MLflow (Local) |
| Data Versioning | DVC |
| API | FastAPI |
| Containerization | Docker |
| Cloud | AWS (ECR, EC2, CodeDeploy) |
| CI/CD | GitHub Actions |

## 📂 Project Structure

    swiggy-delivery-time-prediction-system/
    │
    ├── .dvc/                          # DVC metadata
    ├── .github/
    │   └── workflows/
    │       └── ci-cd.yml              # GitHub Actions pipeline
    │
    ├── data/
    │   ├── raw/                       # Raw dataset (DVC tracked)
    │   ├── cleaned/                   # Cleaned data
    │   ├── interim/                   # Train/Test split
    │   └── processed/                 # Final transformed data
    │
    ├── models/
    │   ├── model.joblib
    │   ├── preprocessor.joblib
    │   ├── power_transformer.joblib
    │   └── stacking_regressor.joblib
    │
    ├── src/
    │   ├── data/
    │   │   ├── data_ingestion.py
    │   │   ├── data_cleaning.py
    │   │   └── data_preprocessing.py
    │   │
    │   ├── models/
    │   │   ├── train.py
    │   │   ├── model_evaluation.py
    │   │   └── model_registry.py
    │   │
    │   └── utils/
    │       └── common.py
    │
    ├── scripts/
    │   ├── data_clean_utils.py
    │   └── sample_predictions.py
    │
    ├── static/                        # Frontend CSS & JS
    ├── templates/                     # HTML templates
    ├── app.py                         # FastAPI inference service
    ├── dvc.yaml                       # DVC pipeline
    ├── params.yaml                    # Hyperparameters
    ├── Dockerfile                     # Docker image
    ├── requirements.txt
    ├── run_information.json           # MLflow run metadata
    └── README.md

## DVC Pipeline

### Run full pipeline

    dvc repro

### Pipeline Stages

| Stage | Description |
| :--- | :--- |
| data_ingestion | Load raw dataset |
| data_cleaning | Data cleaning & validation |
| data_preprocessing | Feature engineering |
| train | Model training |
| evaluation | Model evaluation & MLflow logging |
| model_registry | Register model in MLflow |

## MLflow Experiment Tracking (Local)

### MLflow Features Used
- Parameter logging
- Metric tracking
- Dataset tracking
- Model artifacts
- Model registry
- Model versioning
- Model staging

### Launch Local MLflow UI
All experiments, parameters, metrics, and models are logged locally inside the `mlruns/` directory. To view the dashboard:

    mlflow ui

Then open in your browser:

    http://localhost:5000

### Logged to MLflow
- Model parameters
- Train & test metrics
- Cross-validation metrics
- Trained model
- Preprocessor & transformers
- Dataset inputs
- Model signature

## FastAPI Inference Service

### Run locally

    uvicorn app:app --host 0.0.0.0 --port 8000

### Swagger UI

    http://localhost:8000/docs

### Sample API Request

    {
      "ID": "0x12b4",
      "Delivery_person_ID": "BANGRES19DEL01",
      "Delivery_person_Age": 32,
      "Delivery_person_Ratings": 4.3,
      "Restaurant_latitude": 12.9716,
      "Restaurant_longitude": 77.5946,
      "Delivery_location_latitude": 12.9352,
      "Delivery_location_longitude": 77.6245,
      "Order_Date": "22-02-2026",
      "Time_Orderd": "18:30:00",
      "Time_Order_picked": "18:45:00",
      "Weatherconditions": "Sunny",
      "Road_traffic_density": "Low",
      "Vehicle_condition": 2,
      "Type_of_order": "Snack",
      "Type_of_vehicle": "motorcycle",
      "multiple_deliveries": 0,
      "Festival": "No",
      "City": "Metropolitian"
    }

## Dockerization

### Build Docker image

    docker build -t swiggy-delivery-time-pred .

### Run container

    docker run -p 8000:8000 swiggy-delivery-time-pred

## AWS Deployment (ECR + EC2 + CodeDeploy)

### Push Docker Image to Amazon ECR

    aws ecr get-login-password --region ap-south-1 \
    | docker login --username AWS --password-stdin <AWS_ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com

    docker tag swiggy-delivery-time-pred:latest <ECR_URI>
    docker push <ECR_URI>

### EC2 Setup (Ubuntu – User Data Script)

    #!/bin/bash
    sudo apt update -y
    sudo apt install ruby-full wget -y
    cd /home/ubuntu
    wget https://aws-codedeploy-ap-south-1.s3.ap-south-1.amazonaws.com/latest/install
    chmod +x install
    sudo ./install auto
    sudo systemctl start codedeploy-agent

---

### Required IAM Permissions
- AmazonEC2ContainerRegistryFullAccess
- AWSCodeDeployFullAccess
- AmazonS3FullAccess

## CI/CD Pipeline
- GitHub Actions triggered on push
- Build Docker image
- Push image to Amazon ECR
- Deploy container to EC2 using CodeDeploy

---

## Author
**Zishan Qureshi**