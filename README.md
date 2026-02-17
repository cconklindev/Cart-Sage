# Cart-Sage
Cart-Sage

This project is a Retrieval-Augmented Generation (RAG) chatbot that answers Instacart-style customer support and product catalog questions using LangChain and OpenAI.

Files Included

CartSage.py - Main application source code

requirements.txt – Project dependencies

How to Run

pip install -r requirements.txt
export OPENAI_API_KEY="your_api_key_here"
python CartSage.py --data-dir path/to/csvs

Dataset Required

Instacart Market Basket Analysis CSV files:

products.csv

aisles.csv

departments.csv
