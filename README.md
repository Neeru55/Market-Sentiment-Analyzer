# Market Sentiment Analyzer

Streamlit app to analyze market sentiment on stocks or topics using FinBERT, VADER, spaCy, NewsAPI, and Alpha Vantage. Includes optional separate backtesting module.

## Features
- Stock mode: Alpha Vantage news sentiment + latest price
- Topic mode: NewsAPI + FinBERT sentiment with historical trend
- Entity extraction via spaCy for ticker/sector aggregation
- Optional: separate backtesting app comparing sentiment to returns

## Quickstart
```bash
# Install
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run main app
streamlit run streamlit_app.py
```

## Configuration
Set secrets via environment variables (do NOT hardcode keys):
- `NEWSAPI_KEY` for topic mode (NewsAPI)
- `ALPHA_VANTAGE_KEY` for stock mode (Alpha Vantage)

Windows PowerShell example:
```powershell
setx NEWSAPI_KEY "<your_key_here>"
setx ALPHA_VANTAGE_KEY "<your_key_here>"
```
Open a new terminal for variables to take effect.

## Backtesting (Optional)
Create two files if you want a separate sentiment backtester:
- `backtest_utils.py`
- `backtest_app.py`

Run it:
```bash
streamlit run backtest_app.py --server.port 8502
```

## Notes
- First run will download the FinBERT model (~100–300MB)
- Free API tiers have rate limits
- Keep API keys out of git; use env vars or a secrets manager

