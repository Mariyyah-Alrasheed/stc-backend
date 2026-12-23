# Stock Price Forecasting API

A Flask API that predicts upcoming stock closing prices with an LSTM model and generates an AI investment recommendation for each prediction. It is the backend of the financial projection web app ([frontend](https://github.com/Mariyyah-Alrasheed/Financial-Projection-SNS-Front-end)).

## How it works

1. Pulls the latest daily stock data from Yahoo Finance (`yfinance`), cached in memory for an hour, with Stooq as a fallback source when Yahoo rate-limits the server.
2. Scales the closing prices with the saved MinMaxScaler and builds a 60-day input sequence.
3. A trained LSTM model (TensorFlow/Keras) predicts the next days one by one, feeding each prediction back into the sequence.
4. The predicted prices are sent to the OpenAI API, which returns a buy / hold / sell recommendation with its reasons. If the AI call is unavailable, the API returns a simple recommendation based on the predicted trend.
5. Generates analysis charts (price distribution, outliers, moving averages) for the frontend.

Trained models are included for Apple (AAPL), Microsoft (MSFT) and Google (GOOGL).

## API

| Endpoint | Description |
|---|---|
| `GET /api/predict?company=AAPL&days=4` | Predicted closing prices for the next days |
| `GET /api/investment_advice?company=AAPL&days=4` | AI recommendation based on the prediction |
| `GET /images/<image_name>` | Analysis charts |

## Tech stack

Python, Flask, TensorFlow/Keras (LSTM), scikit-learn, yfinance, OpenAI API, pandas, Matplotlib, Seaborn

## Run locally

```bash
pip install -r requirements.txt
# create a .env file with: OPENAPI_KEY=your_openai_key
python app.py
```
