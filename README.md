# Supply Chain AI Copilot

A mini AI-powered supply chain analytics assistant built for the AI Engineering Intern Challenge.

## Overview
This project analyzes shipment order data from a CSV file and answers natural-language operational questions such as:
- Which warehouse has the highest shipping delay?
- Which product ships fastest?
- What is the average delay per warehouse?
- Which orders were delayed more than 3 days?

The application combines deterministic analytics with AI-based natural-language tool routing.

## Features
- CSV upload and validation
- Column normalization for messy datasets
- Derived metrics such as shipping delay and processing time
- Warehouse and product analytics
- Delay filtering and ranking
- Interactive charts and dashboard
- Natural-language AI copilot using function/tool calling
- CSV export of results
- Deterministic unit tests for analytics functions

## Tech Stack
- Python
- Streamlit
- Pandas
- DuckDB
- Plotly
- OpenAI API
- Pytest

## Architecture
The system is designed in layered components:

1. **Data Loading Layer**
   - Loads uploaded CSV
   - Normalizes column names
   - Validates required columns
   - Parses date fields safely

2. **Metrics Engineering Layer**
   - Computes:
     - processing_time_days
     - shipping_delay_days
     - delay flags
     - delay buckets

3. **Analytics Layer**
   - Deterministic business functions for:
     - warehouse delay analysis
     - product speed analysis
     - delayed order filtering
     - KPI summaries

4. **AI Copilot Layer**
   - Interprets natural-language questions
   - Selects the appropriate analytics tool
   - Extracts parameters like delay threshold
   - Returns grounded explanations based on tool outputs

5. **UI Layer**
   - Streamlit dashboard
   - Interactive visualizations
   - AI copilot tab
   - Downloadable outputs

## Project Structure
```text
supply-chain-ai-copilot/
│
├── app.py
├── requirements.txt
├── README.md
├── .env
├── .gitignore
│
├── data/
│   └── sample_orders.csv
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── metrics.py
│   ├── analytics.py
│   ├── prompts.py
│   ├── ai_copilot.py
│   └── utils.py
│
├── tests/
│   └── test_analytics.py
│
└── .streamlit/
    └── config.toml