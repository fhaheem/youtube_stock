"""
Automatically analyze a transcript to find stock tickers and company names.

This script reads a text file, identifies potential stock tickers and company
names, validates them, and then prints a table of the found stocks.

Usage:
    python auto_analyzer.py <path_to_transcript_file>
"""

import argparse
import re
import yfinance as yf
from transformers import pipeline
from tabulate import tabulate
from tqdm import tqdm
import logging

# Suppress yfinance errors
yf.set_tz_cache_location("/tmp/yfinance_cache")


def get_stock_info(ticker):
    """
    Retrieves stock information for a given ticker.

    Args:
        ticker (str): The stock ticker.

    Returns:
        dict: A dictionary with stock information, or None if the ticker is invalid.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        if info.get('marketCap') is not None:
            return {
                "Ticker": ticker,
                "Company Name": info.get('longName', 'N/A'),
                "Market Cap": info.get('marketCap', 'N/A')
            }
    except Exception:
        # This will catch HTTP errors and other exceptions
        pass
    return None

def find_potential_tickers(text):
    """
    Finds potential tickers using regex. A potential ticker is an all-caps word
    between 1 and 5 characters long.
    """
    return set(re.findall(r'\b[A-Z]{1,5}\b', text))

def extract_entities(text, ner_pipeline):
    """
    Uses a NER pipeline to extract organizations.
    """
    try:
        entities = ner_pipeline(text)
        organizations = [entity['word'] for entity in entities if entity['entity'] == 'ORG']
        return organizations
    except Exception as e:
        print(f"NER pipeline failed: {e}")
        return []


def main():
    parser = argparse.ArgumentParser(description='Automatically analyze a transcript to find stock tickers.')
    parser.add_argument('transcript_file', type=str, help='Path to the transcript file.')
    args = parser.parse_args()

    # Suppress verbose logging from transformers
    logging.getLogger("transformers").setLevel(logging.ERROR)


    with open(args.transcript_file, 'r') as f:
        text = f.read()

    # Find tickers with regex
    potential_tickers = find_potential_tickers(text)

    # Use a NER model to find organizations
    print("Loading NER model...")
    ner_pipeline = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english")
    organizations = extract_entities(text, ner_pipeline)

    # Combine potential tickers and organizations
    all_potential = potential_tickers.union(set(organizations))

    found_stocks = []
    processed_tickers = set()

    print("Validating potential tickers and organizations...")
    for item in tqdm(all_potential, desc="Validating"):
        if item.upper() in processed_tickers:
            continue

        stock_info = get_stock_info(item)
        if stock_info:
            found_stocks.append(stock_info)
        processed_tickers.add(item.upper())


    print("\n--- Found Stocks ---")
    if found_stocks:
        # Sort by ticker for consistent output
        found_stocks = sorted(found_stocks, key=lambda x: x['Ticker'])
        print(tabulate(found_stocks, headers="keys", tablefmt="grid"))
    else:
        print("No stocks found.")


if __name__ == "__main__":
    main()
