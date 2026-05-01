# 🧠 Multi-Domain Support Triage Agent

A production-style AI triage system that automatically classifies user queries into multiple domains (HackerRank, Claude, Visa Support, etc.), routes them to specialized pipelines, retrieves relevant knowledge from a structured corpus, and generates explainable responses with confidence scoring.

This project demonstrates a complete **end-to-end AI pipeline: Classification → Routing → Retrieval → Generation → Explainability.**

---

## 🚀 Key Highlights

- 🔍 **Real-time Multi-Domain Classification**
  Automatically detects query intent across technical, conversational, and support domains.

- 🧠 **Intelligent Routing Engine**
  Dynamically routes queries to the correct domain-specific knowledge pipeline.

- 📊 **Confidence-Based Predictions**
  Each response includes confidence scores to measure prediction reliability.

- 🧾 **Explainable AI Layer**
  Every decision is accompanied by reasoning for transparency.

- ⚡ **Corpus-Based Retrieval System**
  Uses domain-specific knowledge files for grounded responses (reduces hallucination).

- 🧩 **Highly Modular Architecture**
  Easily extendable to new domains like Finance, Medical, Legal, etc.

---

## 🏗️ System Architecture

```text id="arch1"
User Query
   ↓
Preprocessing Layer
   ↓
Domain Classifier (ML / Rule / Embedding based)
   ↓
Routing Engine
   ↓
Domain Corpus Retrieval (Hackerrank / Claude / Visa)
   ↓
Response Generator
   ↓
Confidence Scoring + Explanation Layer
   ↓
Final Output (CSV + Logs)


📂 Project Structure

.
├── main.py                      # Core triage pipeline (classification + routing + response generation)
├── setup_corpus.py             # Scrapes and builds domain-specific knowledge base

├── data/
│   ├── corpus/                 # Knowledge base used for retrieval
│   │   ├── hackerrank.txt      # Coding / DSA domain knowledge
│   │   ├── claude.txt          # AI / assistant-related knowledge
│   │   ├── visa.txt            # Immigration / visa support data
│   │   ├── doc1.txt            # Additional scraped documents
│   │   ├── doc2.txt
│   │   └── doc3.txt
│
│   ├── support_tickets.csv     # Primary input dataset (real test cases)
│   └── sample_support_tickets.csv  # Secondary test dataset

├── output.csv                  # Final model predictions
├── sample_output.csv           # Sample run output
└── log.txt                     # Full execution logs + debugging trace
