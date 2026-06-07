# Predicting Urban Air Quality in Los Angeles

This project uses machine learning to predict daily urban air quality levels in the Los Angeles Basin, focusing on PM2.5 concentration as the target variable. The model combines traffic congestion, weather, seasonal, wildfire, and holiday features to evaluate how well environmental and transportation data can forecast air pollution.

## Project Question

Can we accurately predict urban air quality levels using traffic and weather-related variables?

## Dataset Overview

The project combines multiple data sources:

- US EPA daily PM2.5 measurements from 12 sensors in the Los Angeles area from 2017-2019
- Daily weather data from Los Angeles International Airport
- Traffic congestion incident data within a 2-mile radius of each air quality sensor
- Wildfire occurrence indicators
- Holiday indicators
- Seasonal date features such as day and month

The target variable is `Arithmetic Mean`, representing daily PM2.5 concentration.

## Modeling Approach

Two models were compared:

1. **Linear Regression** as an interpretable baseline model
2. **Random Forest Regressor** as the primary model for capturing nonlinear relationships

The models were evaluated using:

- RMSE
- MAE
- R² score
- 5-fold cross-validation
- 80/20 train-test split
- Spatial holdout validation by sensor location

## Final Model

The final model uses a Random Forest Regressor with traffic, weather, seasonal, wildfire, and holiday features. Latitude and longitude were excluded from the final model because they improved scores but appeared to cause spatial overfitting.

### Final Test Results

| Metric | Score |
|---|---:|
| RMSE | 3.1531 |
| MAE | 2.1354 |
| R² | 0.8081 |

## Key Findings

- Random Forest significantly outperformed Linear Regression.
- Weather variables, especially average wind speed and max temperature, were among the most important predictors.
- Traffic congestion distance and total delay helped explain PM2.5 variation.
- Adding latitude and longitude improved performance, but likely reflected spatial overfitting.
- The model performed best when trained with historical data from the same sensor locations.

## Top Features

| Feature | Importance |
|---|---:|
| Average Wind Speed | 0.2335 |
| Max Temperature | 0.1090 |
| Average Congestion Distance | 0.0830 |
| Day | 0.0741 |
| Wind Direction | 0.0682 |

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest Regression
- Linear Regression
- Cross-validation

## Repository Structure

```text
urban-air-quality-prediction/
├── README.md
├── air_quality_model.py
├── requirements.txt
└── data/
    └── .gitkeep
```

## How to Run

1. Add the cleaned dataset file `la_all_features.csv` to the `data/` folder.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the model:

```bash
python air_quality_model.py
```

## Note

The dataset is not included in this repository. Add `la_all_features.csv` locally before running the model.
