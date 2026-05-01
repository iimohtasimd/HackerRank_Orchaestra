# 🧠 Multi-Domain Support Triage Agent

An intelligent AI-powered triage system that automatically classifies user queries into multiple domains such as HackerRank, Claude-related prompts, and Visa support. It then routes each query to the correct pipeline, retrieves relevant information from a corpus, and generates an explained response with confidence scoring.

Built for hackathons to demonstrate **classification, retrieval, routing, and explainable AI in a modular architecture**.

---

## 🚀 Features

- 🔍 **Multi-Domain Classification**  
  Automatically detects whether a query belongs to HackerRank, Claude, Visa, or general support.

- 🧠 **Intelligent Routing System**  
  Routes queries to the correct domain-specific processing pipeline.

- 📊 **Confidence Scoring**  
  Provides confidence values for predictions to improve transparency.

- 🧾 **Explainable AI Output**  
  Explains why a specific category and answer were selected.

- ⚡ **Fast Retrieval System**  
  Uses a pre-built corpus for quick and relevant responses.

- 🧩 **Modular Design**  
  Easy to extend with new domains and datasets.

---

## 🏗️ Project Structure

```bash
.
├── main.py                      # Core AI triage pipeline (classification + routing + response generation)
├── setup_corpus.py             # Web scraper to build domain knowledge base

├── data/
│   ├── corpus/                 # Knowledge base (generated automatically)
│   │   ├── hackerrank.txt      # HackerRank documentation
│   │   ├── claude.txt          # Claude-related knowledge
│   │   ├── visa.txt            # Visa support knowledge
│   │   ├── doc1.txt            # Additional scraped documents
│   │   ├── doc2.txt
│   │   └── doc3.txt
│
│   ├── support_tickets.csv     # Main input dataset
│   └── sample_support_tickets.csv  # Test dataset

├── output.csv                  # Predictions for support_tickets.csv
├── sample_output.csv           # Predictions for sample dataset
└── log.txt                     # Execution logs and debugging traces
