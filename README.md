# Video Game Success Predictor
**Benha National University — Faculty of Computer Science (El Obour Campus) | Advanced Machine Learning Group Project**

An end-to-end, reproducible machine learning system that predicts commercial video game sales (**Regression**), classifies commercial hit status (**Classification**), and discovers unsupervised market segments (**Clustering**), deployed via an interactive **Streamlit** application.

---

## 1. Problem Definition & Leakage-Free Design
- **Prediction Time:** At launch / early review embargo using game metadata (`Platform`, `Year_of_Release`, `Genre`, `Publisher`, `Developer`, `Rating`) and early critical/user reception (`Critic_Score`, `Critic_Count`, `User_Score`, `User_Count`).
- **Targets:**
  - **Regression:** `Log_Global_Sales = log1p(Global_Sales)` (evaluated in both log space and back-transformed million units).
  - **Classification:** Binary `Hit = 1` if `Global_Sales >= 0.50M`, else `0`.
  - **Clustering:** Unsupervised market segmentation (`K-Means++` & `AgglomerativeClustering`) excluding all sales and target columns.
- **Target Leakage Prevention:** Regional sales (`NA_Sales`, `EU_Sales`, `JP_Sales`, `Other_Sales`) sum directly to `Global_Sales` and are strictly excluded from all inputs. All learned preprocessing steps are encapsulated in scikit-learn `Pipeline` + `ColumnTransformer` objects fit strictly on training data.

---

## 2. Repository Structure
```text
├── app/
│   └── app.py                          # Main Streamlit UI (EDA, Predict, Batch CSV, Models, Clustering, Bonus Lab)
├── data/
│   ├── raw/Video_Games_Sales_as_at_22_Dec_2016.csv
│   └── processed/                      # Cleaned full, train, and test datasets
├── models/                             # Saved .joblib pipelines (no retraining on app startup)
├── notebooks/
│   ├── 01_progress_eda_preprocessing.ipynb
│   ├── 02_modeling_experiments_bonus.ipynb
│   └── build_notebooks.py
├── report/
│   ├── generate_report.py              # Technical report PDF builder
│   └── Video_Game_Success_Predictor_Report.pdf
├── results/                            # Audit report, CV/Test metrics, E01-E09 tables, bonus results
├── sample_inputs/                      # Clean, messy edge-case, and invalid CSVs for live testing
├── src/
│   ├── preprocessing.py                # Audit, cleaning, validation, feature engineering, ColumnTransformer
│   ├── evaluate.py                     # Regression, classification, clustering metrics & timing
│   ├── experiments.py                  # Controlled experiments E01-E09
│   ├── bonus.py                        # Auto model selection, threshold sweep, robustness testing
│   └── train_models.py                 # End-to-end training & artifact generation
├── tests/
│   └── test_pipeline.py                # Unit & integration tests (unittest)
├── streamlit_app.py                    # Streamlit Community Cloud root entrypoint
├── run_app.py                          # Cross-platform Python app launcher
├── run_app.bat                         # Windows 1-click app launcher
├── DEPLOYMENT.md                       # Online Streamlit Community Cloud deployment guide
└── requirements.txt
```

---

## 3. Environment Setup & Installation
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 4. Dataset Access
The raw dataset (`data/raw/Video_Games_Sales_as_at_22_Dec_2016.csv`, 16,719 rows × 16 columns) is already included in `data/raw/` (sourced from the public *Video Game Sales with Ratings* VGChartz + Metacritic Dec 2016 snapshot).

---

## 5. Training, Experiments & Tests
Re-run the full training, tuning, E01–E09 experiments, and bonus evaluations:
```bash
python src/train_models.py
```
Run automated tests:
```bash
python -m unittest discover -s tests -v
```
Re-execute notebooks with outputs:
```bash
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_progress_eda_preprocessing.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling_experiments_bonus.ipynb
```

---

## 6. Launching the Streamlit Application
**Windows 1-click:** Double-click `run_app.bat` or run:
```bash
python run_app.py
```
Or directly via Streamlit CLI:
```bash
streamlit run streamlit_app.py
```
For **online cloud deployment** on Streamlit Community Cloud (`share.streamlit.io`), follow [DEPLOYMENT.md](DEPLOYMENT.md).
