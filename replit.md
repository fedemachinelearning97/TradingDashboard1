# Trading Dashboard

## Overview

This is a Streamlit-based trading dashboard application that provides real-time stock market analysis and technical indicators. The application fetches financial data using yfinance, calculates various technical indicators (SMA, EMA, RSI), and uses machine learning (Random Forest) to analyze trading patterns. It features interactive visualizations built with Plotly for comprehensive market data analysis.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit for the web interface
- **Visualization**: Plotly for interactive charts and graphs
  - Uses `plotly.graph_objects` for custom chart creation
  - Supports subplots via `make_subplots` for multi-panel dashboards
- **Layout**: Wide layout configuration for maximum screen utilization
- **Page Configuration**: Custom page title and icon for branding

### Backend Architecture
- **Data Source**: Yahoo Finance API via `yfinance` library
  - Fetches real-time and historical stock market data
  - No local database for market data storage
- **Data Processing**: Pandas and NumPy for data manipulation and calculations
  - Time-series analysis for stock prices
  - Rolling window calculations for technical indicators
- **Machine Learning**: Scikit-learn Random Forest Classifier
  - Used for pattern recognition in trading signals
  - Train-test split methodology for model validation

### Technical Indicators Module
The application implements several key technical analysis indicators:
- **SMA (Simple Moving Average)**: Rolling mean calculation with configurable periods (default: 20)
- **EMA (Exponential Moving Average)**: Exponentially weighted moving average with span parameter (default: 9)
- **RSI (Relative Strength Index)**: Momentum oscillator measuring speed and magnitude of price changes (default: 14-period)
- **Feature Engineering**: Price change percentages and derived metrics for ML model input

**Design Rationale**: Technical indicators are implemented as pure functions for reusability and testability. The feature engineering approach separates data transformation from model training, allowing flexible experimentation with different indicator combinations.

### Application Entry Points
- **app.py**: Main Streamlit application containing the dashboard logic
- **main.py**: Minimal Python entry point (likely a placeholder or alternative runner)

**Note**: The main.py file appears to be a basic template and may not be actively used in the current implementation.

## External Dependencies

### Third-Party Libraries
- **streamlit**: Web application framework for data science applications
- **yfinance**: Yahoo Finance API wrapper for fetching stock market data
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing and array operations
- **plotly**: Interactive graphing library
- **scikit-learn**: Machine learning library (Random Forest, train-test split)

### Data Sources
- **Yahoo Finance API**: Real-time and historical stock market data
  - No authentication required
  - Free tier limitations may apply
  - Data includes OHLCV (Open, High, Low, Close, Volume) information

### No Database Layer
The application does not implement persistent data storage. All data is fetched on-demand from Yahoo Finance and processed in-memory. This approach:
- **Pros**: Simplifies deployment, ensures fresh data, no database maintenance
- **Cons**: Higher latency for repeated queries, no offline capability, API rate limit dependency

**Future Consideration**: If persistent storage is needed, a time-series database like PostgreSQL with TimescaleDB extension would be appropriate for storing historical market data and user preferences.