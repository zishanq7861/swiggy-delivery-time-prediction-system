# set the base image
FROM python:3.12-slim

# install lightgbm dependency
RUN apt-get update && apt-get install -y libgomp1

# set up the working directory
WORKDIR /app

# copy the requirements file
COPY requirements_docker.txt ./

# install the packages
RUN pip install -r requirements_docker.txt

# copy the app contents
COPY app.py ./
COPY ./models/preprocessor.joblib ./models/preprocessor.joblib
COPY ./scripts/data_clean_utils.py ./scripts/data_clean_utils.py
COPY ./templates ./templates
COPY ./static ./static
COPY ./run_information.json ./

# download and extract the stacking regressor model from GitHub Release
RUN mkdir -p models && \
    python -c "import urllib.request, zipfile; urllib.request.urlretrieve('https://github.com/zishanq7861/swiggy-delivery-time-prediction-system/releases/download/v1.0/stacking_regressor.zip', 'models/stacking_regressor.zip'); zipfile.ZipFile('models/stacking_regressor.zip').extractall('models')" && \
    rm models/stacking_regressor.zip

# expose the port
EXPOSE 8000

# Run the file using command
CMD [ "python","./app.py" ]