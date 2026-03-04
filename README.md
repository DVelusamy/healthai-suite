# HealthAI Suite

A full-stack healthcare AI platform combining medical imaging, clinical NLP, EHR analytics, patient feedback analysis, RAG-powered chatbot, and multilingual medical translation — all served through a FastAPI backend and interactive Streamlit dashboards.

## Problem Statement

Healthcare generates vast amounts of heterogeneous data — radiology images, clinical notes, electronic health records, patient surveys, and vital-sign time series. This project unifies **9 ML/AI capabilities** into a single platform that clinicians and researchers can use to:

- Detect pathologies in chest X-rays (multi-label classification)
- Route clinical notes to the correct medical specialty
- Predict hospital readmission and length of stay
- Discover patient subgroups and comorbidity patterns
- Analyse patient satisfaction trends across hospitals
- Forecast patient vitals with LSTM time-series models
- Ask natural-language questions over all project data (RAG chatbot)
- Translate medical phrases across 5 language pairs

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        Streamlit UI (:8501)                      │
│  Home │ Imaging │ Text │ EHR │ Clustering │ Feedback │ FHIR     │
│       │ Vitals  │ Chatbot │ Translator                          │
└──────────────┬───────────────────────────────────────────────────┘
               │  HTTP (requests)
               ▼
┌──────────────────────────────────────────────────────────────────┐
│                     FastAPI Backend (:8000)                       │
│                                                                  │
│  /imaging/*   /text/*   /ehr/*   /fhir/*   /feedback/*          │
│  /chatbot/*   /translator/*   /health                            │
│                                                                  │
│  ┌────────────┐  ┌────────────┐  ┌──────────────────────┐       │
│  │ Controllers │──│  Services  │──│  ML Models / Torch   │       │
│  └────────────┘  └────────────┘  └──────────────────────┘       │
│         │                                                        │
│  ┌──────┴──────┐                                                │
│  │  SQLAlchemy  │  SQLite (healthai.db)                          │
│  └─────────────┘                                                │
└──────────────────────────────────────────────────────────────────┘
               │
    ┌──────────┴──────────┐
    │  core/data/          │  Raw & processed CSVs
    │  core/sql/           │  ML artifacts, CRUD, schemas
    │  ml_artifacts/       │  Saved models, metrics, FAISS index
    └─────────────────────┘
```

## Streamlit Pages

| # | Page | Description |
|---|------|-------------|
| — | **Home** | Health check, project overview, summary cards |
| 1 | **Imaging Multilabel** | NIH chest X-ray classification — per-class AUC/F1 table, bar chart, train/predict controls |
| 2 | **Text Specialty Classifier** | Medical transcription routing — TF-IDF & BioBERT tabs, confusion metrics, live inference |
| 3 | **EHR Readmit & LOS** | Diabetes readmission (LogReg vs NN vs XGBoost comparison) + LOS regression with gauges |
| 4 | **Clustering & Assoc Rules** | K-Means patient clusters, association rule mining with confidence/lift filters |
| 5 | **Feedback HCAHPS Analytics** | Hospital satisfaction — state rankings, star ratings, sentiment analysis |
| 6 | **FHIR Demo Explorer** | Patient demographics, encounters, observations time-series from MIMIC demo |
| 7 | **Vitals Time-Series** | LSTM training, loss curves, actual-vs-predicted charts, multi-step forecasting |
| 8 | **Healthcare Chatbot** | RAG-powered Q&A — FAISS retrieval + Flan-T5 generation with source citations |
| 9 | **Medical Translator** | MarianMT translation across 5 language pairs with BLEU scoring |

## API Endpoints

### Health (`/health`)
| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service health check |

### Imaging (`/imaging`) — 4 endpoints
| Method | Path | Description |
|--------|------|-------------|
| POST | `/imaging/preprocess` | Preprocess NIH chest X-ray metadata |
| POST | `/imaging/train` | Train DenseNet-121 multi-label classifier |
| POST | `/imaging/metrics` | Fetch metrics for a model run |
| POST | `/imaging/predict` | Predict pathologies on an uploaded image |

### Text / NLP (`/text`) — 5 endpoints
| Method | Path | Description |
|--------|------|-------------|
| POST | `/text/preprocess` | Preprocess MTSamples transcriptions |
| POST | `/text/train` | Train TF-IDF specialty classifier |
| POST | `/text/train-biobert` | Train BioBERT-based classifier |
| POST | `/text/metrics` | Fetch text model metrics |
| POST | `/text/predict` | Classify a clinical note |

### EHR (`/ehr`) — 10 endpoints
| Method | Path | Description |
|--------|------|-------------|
| POST | `/ehr/diabetes/preprocess` | Clean & split diabetes dataset |
| POST | `/ehr/train/readmit` | Train LogReg readmission classifier |
| POST | `/ehr/train/readmit-nn` | Train PyTorch NN readmission classifier |
| POST | `/ehr/train/readmit-xgboost` | Train XGBoost readmission classifier |
| POST | `/ehr/train/los` | Train length-of-stay regressor |
| POST | `/ehr/metrics` | Fetch EHR model metrics |
| POST | `/ehr/cluster` | K-Means patient clustering |
| POST | `/ehr/assoc-rules` | Association rule mining |
| POST | `/ehr/train-lstm` | Train LSTM vitals forecaster |
| POST | `/ehr/predict-lstm` | Predict future vitals for a patient |

### FHIR (`/ehr/fhir`) — 1 endpoint
| Method | Path | Description |
|--------|------|-------------|
| POST | `/ehr/fhir/extract-demo` | Extract MIMIC demo FHIR bundles |

### Feedback (`/feedback`) — 4 endpoints
| Method | Path | Description |
|--------|------|-------------|
| POST | `/feedback/preprocess` | Preprocess HCAHPS survey data |
| POST | `/feedback/summary` | Generate hospital feedback summary |
| POST | `/feedback/train-sentiment` | Train sentiment classifier |
| POST | `/feedback/predict-sentiment` | Predict sentiment of feedback text |

### Chatbot (`/chatbot`) — 2 endpoints
| Method | Path | Description |
|--------|------|-------------|
| POST | `/chatbot/build-index` | Build FAISS vector index from project data |
| POST | `/chatbot/ask` | Ask a healthcare question (RAG pipeline) |

### Translator (`/translator`) — 2 endpoints
| Method | Path | Description |
|--------|------|-------------|
| POST | `/translator/translate` | Translate medical text between languages |
| GET | `/translator/supported-pairs` | List supported language pairs |

**Total: 29 endpoints**

## Model Performance

| Model | Type | Key Metric | Value |
|-------|------|------------|-------|
| NIH Chest X-ray | DenseNet-121 multi-label | Mean AUC | 0.5298 |
| Text Specialty | TF-IDF + LogReg | Test Accuracy | 31.64% |
| Readmission (LogReg) | Sklearn Pipeline | Test Accuracy / ROC-AUC | 89.12% / 0.6581 |
| Readmission (NN) | PyTorch Feedforward | Test Accuracy / ROC-AUC | 88.21% / 0.6085 |
| Readmission (XGBoost) | XGBClassifier | Test Accuracy / ROC-AUC | 89.19% / 0.6885 |
| Length of Stay | RF Regressor | Test R² / MAE | 0.4454 / 1.63 |
| LSTM Vitals | PyTorch LSTM | Test RMSE / MAE | 81.91 / 48.21 |
| Sentiment | TF-IDF + LogReg | Test Accuracy | 98.90% |
| Chatbot (RAG) | MiniLM + Flan-T5 | 71 indexed documents | — |
| Translator | MarianMT (5 pairs) | BLEU (sample) | 0.86–1.0 |

## Datasets

| Dataset | Source | Rows | Description |
|---------|--------|------|-------------|
| NIH Chest X-ray | NIH Clinical Center | 112,120 | 15-class multi-label radiograph metadata |
| MTSamples | Kaggle | 4,966 | Medical transcriptions across 40+ specialties |
| Diabetes Readmission | UCI ML Repository | 101,766 | 10 years of diabetic encounter records |
| HCAHPS | CMS (Medicare) | 3,183 | Hospital patient satisfaction star ratings |
| MIMIC Demo (FHIR) | PhysioNet | 100 patients | Demographics, encounters, observations |

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Frontend** | Streamlit 1.54, Plotly, Pandas |
| **Backend** | FastAPI, Uvicorn, Pydantic, SQLAlchemy |
| **Database** | SQLite |
| **Deep Learning** | PyTorch (Feedforward NN, LSTM, DenseNet-121) |
| **ML** | scikit-learn, XGBoost, mlxtend |
| **NLP** | HuggingFace Transformers, BioBERT, Flan-T5, MarianMT |
| **Vector Search** | FAISS (faiss-cpu) |
| **Translation** | Helsinki-NLP/opus-mt (5 language pairs) |
| **Embeddings** | sentence-transformers/all-MiniLM-L6-v2 |

## Setup

### Prerequisites

- Python 3.11+
- ~4 GB disk space for HuggingFace model downloads (cached on first use)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd healthcare

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Environment Variables (optional)

Create a `.env` file (or rely on defaults):

```env
DATABASE_URL=sqlite:///core/sql/healthai.db
```

## Running the Application

### Option 1: Direct (recommended for development)

```bash
# Terminal 1 — Start FastAPI backend
python -m uvicorn main:app --port 8000

# Terminal 2 — Start Streamlit frontend
streamlit run streamlit_app/Home.py
```

The API will be at `http://localhost:8000` (docs at `/docs`).
The dashboard will be at `http://localhost:8501`.

### Option 2: Using the run script

```bash
chmod +x run.sh
./run.sh
```

### Option 3: Docker

```bash
# Build and start all services
docker-compose up --build -d

# Or use the helper scripts
./build_all.sh
./start_all.sh
```

Services:
- API: `http://localhost:8000`
- Streamlit: `http://localhost:8501`

Stop everything:
```bash
./stop_all.sh
# or
docker-compose down
```

## Project Structure

```
healthcare/
├── main.py                          # FastAPI app entrypoint
├── requirements.txt                 # Python dependencies
├── Dockerfile                       # Multi-stage Docker build
├── docker-compose.yml               # API + Streamlit services
├── run.sh                           # Local run script
├── build_all.sh / start_all.sh      # Docker helper scripts
├── stop_all.sh / restart_all.sh
│
├── core/
│   ├── commons/                     # Config, logger
│   ├── data/
│   │   ├── raw/                     # Original datasets
│   │   └── processed/               # Cleaned & split CSVs
│   └── sql/
│       ├── apis/
│       │   ├── routes/              # FastAPI routers (7 domains)
│       │   └── schemas/             # Pydantic request/response models
│       ├── controllers/             # Business logic layer
│       ├── crud/                    # SQLAlchemy CRUD operations
│       ├── database/                # DB engine, session, migrations
│       ├── ml_artifacts/            # Saved models, metrics, FAISS index
│       └── utils/                   # ML service functions
│
└── streamlit_app/
    ├── Home.py                      # Landing page
    └── pages/                       # 9 domain pages (01–09)
```

## License

This project is for educational and research purposes.
