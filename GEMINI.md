# Gemini Code Assistant Context

## Project Overview

This project is a Python-based toolkit for analyzing stock market mentions in YouTube videos. The main goal is to identify ticker symbols discussed in financial YouTube channels, analyze the sentiment of the conversation, and correlate it with stock performance.

The pipeline consists of several scripts:
1.  **`fetch_transcripts.py`**: Fetches video transcripts and metadata from specified YouTube channels.
2.  **`process_transcripts.py`**: Extracts ticker symbols from the transcripts, performs an initial sentiment analysis using VADER, and fetches historical price data using `yfinance`.
3.  **`analyze_mentions.py`**: Uses a more sophisticated RoBERTa-based sentiment analysis model from the `transformers` library to provide a weighted analysis of ticker mentions.
4.  **`ml_analysis.py`**: An end-to-end machine learning experiment to find correlations between video sentiment and stock returns.

## Building and Running

### Setup

1.  Create and activate a Python virtual environment. For example:
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    ```
2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Set the YouTube API key as an environment variable:
    ```bash
    export YT_API_KEY='your_youtube_api_key'
    ```

### Execution

The scripts are designed to be run in sequence.

1.  **Fetch Transcripts**:
    ```bash
    python fetch_transcripts.py --channel <channel_url> --out-dir data/transcripts
    ```
2.  **Process Transcripts (VADER sentiment)**:
    ```bash
    python process_transcripts.py --transcript-dir data/transcripts --metadata data/transcripts/metadata.json --output data/ticker_mentions.csv
    ```
3.  **Analyze Mentions (RoBERTa sentiment)**:
    ```bash
    python analyze_mentions.py --transcript-dir data/transcripts --metadata data/transcripts/metadata.json --output data/ticker_weights.csv
    ```
4.  **Run ML Experiment**:
    ```bash
    python ml_analysis.py
    ```

## Development Conventions

*   The project is structured as a collection of standalone Python scripts.
*   It uses standard libraries for data science and machine learning, such as `pandas`, `numpy`, `scikit-learn`, and `matplotlib`.
*   Sentiment analysis is performed using both `nltk` (VADER) and the `transformers` library (RoBERTa), allowing for different levels of analysis.
*   Configuration and parameters are passed via command-line arguments.
*   There are some tests in the `tests/` directory that demonstrate how to use `yt-dlp` and `whisper` for audio download and transcription.
