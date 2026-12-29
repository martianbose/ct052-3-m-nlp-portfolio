# CT052-3-M-NLP: Spelling Correction & Multi-Class News Classification

Postgraduate NLP project for CT052-3-M-NLP (M.Sc. in Artificial Intelligence, Asia Pacific University of Technology & Innovation).

## Overview
- Part A Task 1: Noisy-channel probabilistic scoring, Damerau-Levenshtein edit distance, SymSpell-style delete indexing concepts, and a PyQt6 GUI specification.
- Part A Task 2: BBC News multi-class classification across Business, Entertainment, Politics, Sport, and Tech using regex cleaning, NLTK stop-word removal, POS-tagged WordNet lemmatization, TF-IDF (1,2), and 5-fold stratified GridSearchCV.
- Part B: Streamlit deployment (app.py) with Platt scaling calibration, category badges, probability charts, and latency tracking.

## System Architecture Diagram
```mermaid
flowchart TB
    subgraph T1[Part A Task 1: Spelling Correction]
        A1[Raw Domain Corpus] --> A2[Normalization & Tokenization]
        A2 --> A3[Lexicon Hash-Map & Delete Index]
        A3 --> A4[Dual Error Detection]
        A4 --> A5[Damerau-Levenshtein & Noisy Channel Ranking]
        A5 --> A6[PyQt6 GUI Spec]
    end
    subgraph T2[Part A Task 2: Text Classification]
        B1[BBC News Dataset] --> B2[Cleaning & Stop-Word Removal]
        B2 --> B3[POS-Tagged WordNet Lemmatization]
        B3 --> B4[TF-IDF Vectorizer 1,2]
        B4 --> B5[5-Fold GridSearchCV Models]
        B5 --> B6[Serialized Artifacts .pkl]
    end
    subgraph PB[Part B: Streamlit App]
        C1[User News Text Input] --> C2[Preprocessing Pipeline]
        C2 --> C3[TF-IDF Transform]
        B6 -.-> C3
        C3 --> C4[Linear SVM + Platt Scaling]
        B6 -.-> C4
        C4 --> C5[Badge, Probabilities & Latency]
    end
```

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- Reconcile evaluation metrics and TF-IDF feature dimensions across docs/ and your serialized artifacts before publishing final claims.
