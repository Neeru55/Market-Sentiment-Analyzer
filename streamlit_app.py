import streamlit as st
import requests
import re
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import pandas as pd
import datetime
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
import yfinance as yf
import os

NEWSAPI_KEY = os.getenv('NEWSAPI_KEY')
NEWSAPI_URL = 'https://newsapi.org/v2/everything'
ALPHA_VANTAGE_KEY = os.getenv('ALPHA_VANTAGE_KEY')
ALPHA_VANTAGE_URL = 'https://www.alphavantage.co/query'

TICKER_COMPANY_MAP = {
    'AAPL': 'Apple', 'MSFT': 'Microsoft', 'GOOGL': 'Google', 'AMZN': 'Amazon', 'TSLA': 'Tesla',
    'META': 'Meta', 'XOM': 'Exxon', 'BP': 'BP', 'NFLX': 'Netflix', 'NVDA': 'Nvidia', 'JPM': 'JPMorgan',
    'BAC': 'Bank of America', 'WMT': 'Walmart', 'DIS': 'Disney', 'V': 'Visa', 'MA': 'Mastercard',
    'PFE': 'Pfizer', 'T': 'AT&T', 'GE': 'GE', 'GM': 'GM', 'F': 'Ford', 'BA': 'Boeing', 'IBM': 'IBM',
    'ORCL': 'Oracle', 'INTC': 'Intel', 'CSCO': 'Cisco', 'CVX': 'Chevron', 'PEP': 'Pepsi', 'KO': 'Coca-Cola',
    'MCD': 'McDonald', 'SBUX': 'Starbucks', 'NKE': 'Nike', 'C': 'Citi', 'GS': 'Goldman Sachs',
    'WFC': 'Wells Fargo', 'UNH': 'UnitedHealth', 'HD': 'Home Depot', 'PG': 'Procter & Gamble',
    'JNJ': 'Johnson & Johnson', 'MRK': 'Merck', 'ABBV': 'AbbVie', 'LLY': 'Eli Lilly', 'TMO': 'Thermo Fisher',
    'DHR': 'Danaher', 'BMY': 'Bristol Myers', 'AMGN': 'Amgen', 'GILD': 'Gilead', 'REGN': 'Regeneron',
    'VRTX': 'Vertex', 'AZN': 'AstraZeneca', 'SNY': 'Sanofi', 'NVS': 'Novartis', 'RHHBY': 'Roche',
    'BNTX': 'BioNTech', 'MRNA': 'Moderna', 'CVS': 'CVS', 'CI': 'Cigna', 'ANTM': 'Anthem', 'HUM': 'Humana',
    'CNC': 'Centene', 'ELV': 'Elevance', 'MOH': 'Molina', 'GSK': 'GSK', 'ZTS': 'Zoetis', 'IDXX': 'IDEXX',
    'ALGN': 'Align', 'STE': 'Steris', 'SYK': 'Stryker', 'EW': 'Edwards', 'ISRG': 'Intuitive Surgical',
    'BSX': 'Boston Scientific', 'MDT': 'Medtronic', 'ABT': 'Abbott', 'BDX': 'Becton Dickinson',
    'DXCM': 'Dexcom', 'RMD': 'ResMed', 'PKI': 'PerkinElmer', 'MTD': 'Mettler Toledo', 'BIO': 'Bio-Rad',
    'A': 'Agilent', 'WAT': 'Waters', 'ILMN': 'Illumina', 'TECH': 'Bio-Techne', 'QGEN': 'Qiagen',
    'CRL': 'Charles River', 'LH': 'LabCorp', 'NEOG': 'Neogen', 'SGEN': 'Seagen', 'EXAS': 'Exact Sciences',
    'NVCR': 'NovoCure', 'FMS': 'Fresenius', 'BAX': 'Baxter', 'BHC': 'Bausch', 'ALNY': 'Alnylam',
    'SRPT': 'Sarepta', 'IONS': 'Ionis', 'BLUE': 'bluebird', 'VIR': 'Vir', 'ARWR': 'Arrowhead',
    'SLDB': 'Solid Biosciences', 'CRSP': 'CRISPR', 'EDIT': 'Editas', 'NTLA': 'Intellia', 'SGMO': 'Sangamo',
    'BEAM': 'Beam', 'BNGO': 'Bionano', 'PACB': 'Pacific Biosciences', 'TWST': 'Twist', 'CDNA': 'CareDx',
    'GH': 'Guardant', 'NTRA': 'Natera', 'FLGT': 'Fulgent', 'MYGN': 'Myriad', 'NVTA': 'Invitae',
    'TXG': '10x Genomics', 'NSTG': 'NanoString', 'SILK': 'Silk Road', 'AXNX': 'Axonics', 'INSP': 'Inspire',
    'IRTC': 'iRhythm', 'LVGO': 'Livongo', 'TDOC': 'Teladoc', 'DOCS': 'Doximity', 'AMWL': 'American Well',
    'ONEM': '1Life', 'CANO': 'Cano', 'OSCR': 'Oscar', 'HIMS': 'Hims', 'GDRX': 'GoodRx', 'SMLR': 'Semler',
    'PGNY': 'Progyny',
}
COMPANY_TICKER_MAP = {v.lower(): k for k, v in TICKER_COMPANY_MAP.items()}

# Load spaCy model and VADER analyzer
nlp = spacy.load('en_core_web_sm')
vader = SentimentIntensityAnalyzer()

# Load FinBERT model and tokenizer
finbert_tokenizer = AutoTokenizer.from_pretrained('yiyanghkust/finbert-tone')
finbert_model = AutoModelForSequenceClassification.from_pretrained('yiyanghkust/finbert-tone', torch_dtype=torch.float32)

# Add sector mapping for companies
# SECTOR_MAP = { ... }  # Removed static mapping

# Sector keywords for fallback mapping
SECTOR_KEYWORDS = {
    'Energy': ['oil', 'gas', 'energy', 'petroleum', 'refinery', 'fuel', 'power', 'electricity'],
    'Automotive': ['car', 'automotive', 'vehicle', 'auto', 'tesla', 'ford', 'gm', 'toyota', 'honda'],
    'Technology': ['tech', 'software', 'hardware', 'chip', 'semiconductor', 'cloud', 'ai', 'apple', 'microsoft', 'google', 'amazon', 'meta', 'intel', 'ibm', 'oracle', 'nvidia'],
    'Financials': ['bank', 'finance', 'financial', 'investment', 'jpmorgan', 'citi', 'goldman', 'wells fargo', 'visa', 'mastercard'],
    'Healthcare': ['health', 'pharma', 'biotech', 'drug', 'vaccine', 'hospital', 'medical', 'doctor', 'pfizer', 'moderna', 'johnson', 'lilly', 'abbvie'],
    'Consumer Discretionary': ['retail', 'consumer', 'nike', 'starbucks', 'mcdonald', 'amazon', 'tesla', 'home depot'],
    'Consumer Staples': ['food', 'beverage', 'pepsi', 'coca-cola', 'walmart', 'procter', 'p&g'],
    'Industrials': ['industrial', 'manufacturing', 'boeing', 'ge'],
    'Communication Services': ['media', 'disney', 'netflix', 'telecom', 'at&t'],
}

def get_news(query, page_size=20):
    params = {
        'q': query,
        'language': 'en',
        'sortBy': 'publishedAt',
        'pageSize': page_size,
        'apiKey': NEWSAPI_KEY
    }
    response = requests.get(NEWSAPI_URL, params=params)
    data = response.json()
    return data.get('articles', [])

def get_alpha_vantage_news(ticker):
    params = {
        'function': 'NEWS_SENTIMENT',
        'tickers': ticker,
        'apikey': ALPHA_VANTAGE_KEY
    }
    response = requests.get(ALPHA_VANTAGE_URL, params=params)
    data = response.json()
    return data.get('feed', [])

def get_alpha_vantage_price(ticker):
    params = {
        'function': 'TIME_SERIES_INTRADAY',
        'symbol': ticker,
        'interval': '60min',
        'apikey': ALPHA_VANTAGE_KEY
    }
    response = requests.get(ALPHA_VANTAGE_URL, params=params)
    data = response.json()
    time_series = data.get('Time Series (60min)', {})
    if time_series:
        latest_time = sorted(time_series.keys())[-1]
        latest_price = float(time_series[latest_time]['4. close'])
        return latest_time, latest_price
    return None, None

def extract_companies(text):
    doc = nlp(text)
    companies = set()
    for ent in doc.ents:
        if ent.label_ == 'ORG':
            name = ent.text.lower()
            if name in COMPANY_TICKER_MAP:
                companies.add(COMPANY_TICKER_MAP[name])
    return companies

def analyze_sentiment_vader(text):
    score = vader.polarity_scores(text)['compound']
    if score > 0.1:
        return 'positive', score
    elif score < -0.1:
        return 'negative', score
    else:
        return 'neutral', score

def analyze_sentiment_finbert(text):
    inputs = finbert_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v for k, v in inputs.items()}
    with torch.no_grad():
        outputs = finbert_model(**inputs)
        scores = outputs.logits[0].cpu().numpy()
        probs = np.exp(scores) / np.sum(np.exp(scores))
        sentiment_id = np.argmax(probs)
        # FinBERT: 0=negative, 1=neutral, 2=positive
        if sentiment_id == 2:
            return 'positive', float(probs[2])
        elif sentiment_id == 0:
            return 'negative', -float(probs[0])
        else:
            return 'neutral', 0.0

def sentiment_pie_chart(news_by_sentiment):
    labels = ['Positive', 'Negative', 'Neutral']
    sizes = [len(news_by_sentiment['positive']), len(news_by_sentiment['negative']), len(news_by_sentiment['neutral'])]
    colors = ['#4CAF50', '#F44336', '#9E9E9E']
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=None,  # No labels on the chart itself
        colors=colors,
        autopct='%1.0f%%',
        startangle=90,
        counterclock=False,
        textprops={'fontsize': 12, 'color': 'black'}
    )
    ax.axis('equal')
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.tight_layout(pad=0)
    return fig, sizes

def prediction_box(prediction, label):
    if prediction == 'likely to gain':
        st.success(label)
    elif prediction == 'likely to lose':
        st.error(label)
    else:
        st.info(label)

def show_news(news_list, icon, max_show=3):
    show_all = False
    if len(news_list) > max_show:
        if st.button(f'Show more {icon} news', key=f'showmore_{icon}_{id(news_list)}'):
            show_all = True
    for i, (headline, score, url) in enumerate(news_list):
        if show_all or i < max_show:
            st.markdown(f"{icon} [{headline}]({url})")

def get_news_for_date(query, date):
    # Fetch news for a specific date (00:00 to 23:59)
    from_date = date.strftime('%Y-%m-%d')
    to_date = (date + datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    params = {
        'q': query,
        'language': 'en',
        'from': from_date,
        'to': to_date,
        'sortBy': 'publishedAt',
        'pageSize': 30,
        'apiKey': NEWSAPI_KEY
    }
    response = requests.get(NEWSAPI_URL, params=params)
    data = response.json()
    return data.get('articles', [])

def get_sector_from_ticker(ticker):
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return info.get('sector', None)
    except Exception as e:
        print(f"Error fetching sector for {ticker}: {e}")
        return None

def get_ticker_from_name(company_name):
    # yfinance does not have a direct search, but you can use Yahoo Finance web scraping or other APIs
    # For now, you may need to map names to tickers manually or use another API for this step
    pass

def main():
    st.set_page_config(page_title='Market Sentiment Analyzer', layout='wide')
    st.markdown('<h1 style="font-size:2.5rem; margin-bottom:0.5em;">📈 Market Sentiment Analyzer <span style="font-size:1.2rem; color:#888;">(Dual API)</span></h1>', unsafe_allow_html=True)
    st.write('Analyze market sentiment for stocks or topics using real-time news and AI-powered NLP. Choose a mode below:')
    st.divider()
    mode = st.radio('Analysis Mode', ['Stock', 'Topic'])
    st.divider()
    # Show helpful notices if API keys are missing (to avoid committing secrets)
    if mode == 'Stock' and not ALPHA_VANTAGE_KEY:
        st.info('Set environment variable "ALPHA_VANTAGE_KEY" to enable stock mode (Alpha Vantage).')
    if mode == 'Topic' and not NEWSAPI_KEY:
        st.info('Set environment variable "NEWSAPI_KEY" to enable topic mode (NewsAPI).')
    if mode == 'Stock':
        ticker = st.text_input('Enter Stock Ticker (e.g., TSLA, AAPL)').upper()
        if st.button('Analyze Stock') and ticker:
            with st.spinner('Fetching news and price...'):
                news = get_alpha_vantage_news(ticker)
                time, price = get_alpha_vantage_price(ticker)
            col1, col2 = st.columns([2, 1], gap='large')
            with col1:
                st.markdown('### 📰 News Headlines & Sentiment')
                st.divider()
                if not news:
                    st.warning('No news found for this ticker.')
                else:
                    for item in news[:10]:
                        sentiment = item['overall_sentiment_label']
                        if sentiment.lower() == 'bullish':
                            st.success(f"🟢 [+] [{item['title']}]({item['url']}) ({sentiment})")
                        elif sentiment.lower() == 'bearish':
                            st.error(f"🔴 [-] [{item['title']}]({item['url']}) ({sentiment})")
                        else:
                            st.info(f"⚪ [ ] [{item['title']}]({item['url']}) ({sentiment})")
            with col2:
                st.markdown('### 💲 Latest Stock Price')
                st.divider()
                if time and price:
                    st.metric(label=f"{ticker}", value=f"${price}", delta=None)
                    st.caption(f"As of {time}")
                else:
                    st.warning('Could not fetch latest price.')
    else:
        query = st.text_input('Enter Topic or Keyword (e.g., Russia, AI, Tesla)')
        st.caption('Tip: For best results, try popular topics like "AI", "Tesla", "Apple", "Bitcoin", or "Ukraine".')
        # Historical sentiment trends UI
        hist_days = st.selectbox('Show sentiment trend for last N days', [7, 14, 30], index=0)
        if st.button('Analyze Topic') and query:
            with st.spinner('Fetching and analyzing news...'):
                # Historical sentiment trend calculation
                today = datetime.date.today()
                dates = [today - datetime.timedelta(days=i) for i in range(hist_days-1, -1, -1)]
                hist_sentiments = []
                for d in dates:
                    articles = get_news_for_date(query, d)
                    scores = []
                    for article in articles:
                        headline = article['title']
                        description = article.get('description', '') or ''
                        content = f"{headline}. {description}"
                        sentiment, score = analyze_sentiment_finbert(content)
                        scores.append(score)
                    avg_score = sum(scores)/len(scores) if scores else None
                    hist_sentiments.append(avg_score)
                # Show sentiment trend chart (always, even if some days have no news)
                st.markdown('### 📈 Historical Sentiment Trend')
                df_trend = pd.DataFrame({'Date': dates, 'Sentiment': hist_sentiments})
                st.line_chart(df_trend.set_index('Date'))
                if all(x is None for x in hist_sentiments):
                    st.info('No news found for this topic in the selected date range. Try a more popular topic!')
                elif any(x is None for x in hist_sentiments):
                    st.caption('Some days have no news. These are shown as gaps in the trend.')
                # --- Existing code for current day analysis ---
                articles = get_news(query)
            if not articles:
                st.warning('No news found. Try a more popular topic like "AI", "Tesla", or "Apple".')
                return
            news_by_sentiment = {'positive': [], 'negative': [], 'neutral': []}
            stock_sentiment = {}
            reasons = {}
            sector_sentiment = {}
            sector_reasons = {}
            for article in articles:
                headline = article['title']
                description = article.get('description', '') or ''
                url = article.get('url', '')
                content = f"{headline}. {description}"
                sentiment, score = analyze_sentiment_finbert(content)
                news_by_sentiment[sentiment].append((headline, score, url))
                tickers = extract_companies(content)
                # Only assign company/sector if topic is in the headline
                if query.lower() in headline.lower():
                    for ticker in tickers:
                        if ticker not in stock_sentiment:
                            stock_sentiment[ticker] = []
                            reasons[ticker] = []
                        stock_sentiment[ticker].append(score)
                        reasons[ticker].append((headline, sentiment, score, url))
                        sector = get_sector_from_ticker(ticker)
                        if sector:
                            if sector not in sector_sentiment:
                                sector_sentiment[sector] = []
                                sector_reasons[sector] = []
                            sector_sentiment[sector].append(score)
                            sector_reasons[sector].append((headline, sentiment, score, url))
            st.subheader('📊 Sentiment Distribution')
            pie_col, summary_col = st.columns([1, 4])
            fig, sizes = sentiment_pie_chart(news_by_sentiment)
            with pie_col:
                st.pyplot(fig, use_container_width=True)
            with summary_col:
                st.markdown(f"<div style='font-size:1.1rem;'><span style='color:#4CAF50;'>🟢 Positive: {sizes[0]}</span> &nbsp; <span style='color:#F44336;'>🔴 Negative: {sizes[1]}</span> &nbsp; <span style='color:#9E9E9E;'>⚪ Neutral: {sizes[2]}</span></div>", unsafe_allow_html=True)
            st.divider()
            st.subheader('📈 Stock Predictions')
            if not stock_sentiment:
                st.info('No clear stock mentions found in the news.')
            else:
                for ticker, scores in stock_sentiment.items():
                    avg_score = sum(scores) / len(scores)
                    if avg_score > 0.1:
                        prediction = 'likely to gain'
                    elif avg_score < -0.1:
                        prediction = 'likely to lose'
                    else:
                        prediction = 'no clear direction'
                    prediction_box(prediction, f"{ticker} ({TICKER_COMPANY_MAP[ticker]})")
                    with st.expander('Reason(s):'):
                        for headline, sentiment, score, url in reasons[ticker]:
                            st.markdown(f"- [{headline}]({url}) [{sentiment}, score={score:.2f}]")
            st.divider()
            st.subheader('🏢 Sector Predictions')
            if not sector_sentiment:
                st.info('No clear sector mentions found in the news.')
            else:
                for sector, scores in sector_sentiment.items():
                    avg_score = sum(scores) / len(scores)
                    if avg_score > 0.1:
                        prediction = 'likely to gain'
                    elif avg_score < -0.1:
                        prediction = 'likely to lose'
                    else:
                        prediction = 'no clear direction'
                    prediction_box(prediction, f"{sector}")
                    with st.expander('Reason(s):'):
                        for headline, sentiment, score, url in sector_reasons[sector]:
                            st.markdown(f"- [{headline}]({url}) [{sentiment}, score={score:.2f}]")
            st.divider()
            st.subheader('📰 News')
            with st.expander('🟢 Good News'):
                show_news(news_by_sentiment['positive'], '🟢')
            with st.expander('🔴 Bad News'):
                show_news(news_by_sentiment['negative'], '🔴')
            with st.expander('⚪ Neutral News'):
                show_news(news_by_sentiment['neutral'], '⚪')
            st.divider()

if __name__ == "__main__":
    main() 