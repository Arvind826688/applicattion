# Profile Similarity & Matching App

A local Flask web application that computes cosine similarity across user interest and affiliation vectors to recommend top matches.

**Status:** Prototype (local demo with 40 in-memory profiles)

## Key Capabilities

- **Cosine Similarity Engine** (`app.py`): Computes similarity across binary `interests` and `affiliations` vectors using `scikit-learn` and `numpy`.
- **Web Interface** (`templates/index.html`, `templates/similar.html`): Browse profiles and inspect similarity matches locally.

## Architecture

```mermaid
flowchart LR
    Browser["Browser (index.html / similar.html)"] -->|HTTP| Flask["Flask (app.py)"]
    Flask --> Profiles["In-Memory Demo Profiles (40)"]
    Flask --> Sim["scikit-learn cosine_similarity"]
```

## Quick Start

```bash
pip install flask scikit-learn numpy
python app.py
```

## Tech Stack
- Python, Flask, scikit-learn, NumPy, HTML/CSS.

## License
No license file is currently present in this repository.