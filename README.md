# CareerLens

CareerLens is a local career-guidance prototype. It reads a text-based PDF resume, suggests three of 13 technical career areas using a trained TF-IDF + Logistic Regression model, compares reviewed skills against O*NET software examples, and retrieves cited occupation evidence with local semantic embeddings. It is not a hiring, ranking, rejection or suitability tool.

## Quick start (Windows)

1. Open the `CareerLens` folder in VS Code and choose **Terminal > New Terminal**.
2. Run these PowerShell commands, one at a time (Python 3.13 and internet are needed for the first installation):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open the Local URL shown in the terminal. Choose **Use a sample** for a demo, or upload a PDF (up to 5 MB, 20 pages). Review and edit extracted text, click **Analyze resume**, confirm or correct the detected skills, select a career area and ask an occupation question. The bundled model, O*NET CSVs, precomputed index and ONNX embedding model let the app run without network after installation. The bundled quantized embedding model targets x86 CPUs supporting AVX2. The software can need several seconds to load the first time.

Only load trusted `.joblib` files: they can execute code on loading. Do not commit personal resumes, secrets or virtual environments. The app processes resumes on the server where it is running: on your computer for a local installation, or on the hosting provider when deployed online. It keeps analysis in the Streamlit session and does not intentionally save uploaded resumes; users should avoid sensitive data and may use the fictional sample. Hosting-provider logs and retention are governed by the provider. Streamlit telemetry settings depend on your local configuration.

## What happens

1. PyMuPDF extracts PDF text. The app attempts to select Skills, Experience and Projects sections, strips obvious contact patterns and known role names, and asks the user to review the result. Multi-column layouts can be misread; scanned PDFs need OCR and are unsupported.
2. The 13-class classifier ranks career categories and displays examples of input terms that contribute positively to each model score. The terms are not proof of proficiency or complete explanations. A warning flags text with fewer than 10 distinct model-recognized words; this is a heuristic, not a calibrated confidence threshold. Out-of-scope resumes may still receive a ranking. Editing the reviewed text hides old results until the user analyzes it again.
3. A small, editable dictionary identifies technical skills. The app compares confirmed skills against selected O*NET 31.1 in-demand software examples for a roughly mapped occupation. "Not mentioned" does not mean absent or deficient; role requirements vary.
4. Local `all-MiniLM-L6-v2` embeddings search 197 O*NET description, task and software-skill passages across eight mapped occupations. The app assembles an **extractive retrieval-augmented answer** and links each passage to O*NET. It does not use an LLM or generate free-form prose. The manually selected role-to-occupation mapping is approximate, and O*NET describes U.S. occupations.

## Evaluation and limitations

- The model was trained with 3,222 profiles from one synthetic source plus 316 records from another, with the latter weighted 6x. Its 403-example same-generator synthetic test scored 403/403; the previous 25-example synthetic test, **reused during development**, scored 25/25. These do **not** establish real-resume performance.
- On 26 manually authored fictional smoke examples (two per category), top-1 accuracy was **25/26 (96.2%)**, macro F1 **0.959**, and top-3 contained the expected role in **26/26**. This tiny developer-authored set is not representative or independently annotated. The [confusion matrix](docs/confusion_matrix_fictional.png) and [per-example results](data/index/example_classification_metrics.json) are included.
- On 16 developer-authored occupation questions, retrieval occupation Hit@5 was **16/16** and MRR@5 **0.938**. A hit means the expected occupation code appeared in the top five; it does not establish that the retrieved passage answers the question. Cases and results are included in `retrieval_eval.json` and `data/index/retrieval_metrics.json`.
- The baseline was trained and evaluated on synthetic source-specific patterns; exact title masking is incomplete, and the training representation differs from PDF extraction. Real-resume validation, out-of-scope detection, calibration, broader skills coverage and independent passage-level relevance evaluation remain open work.

See [evaluation details](docs/EVALUATION.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

## Run checks

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_analysis_tools test_13_model test_evidence test_app_integration
.\.venv\Scripts\python.exe evaluate_examples.py
.\.venv\Scripts\python.exe evaluate_retrieval.py
```

To rebuild the index after an intentional O*NET/model update, run `.\.venv\Scripts\python.exe build_index.py`; re-run retrieval evaluation and review licensing and changed data. Training scripts require `.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt`, the two separately downloaded synthetic datasets, and explicit file paths. Source revisions and reproduction notes appear in the scripts and `docs/EVALUATION.md`.

## Project structure

- `app.py` - Streamlit user interface.
- `analysis_tools.py` - PDF extraction, review-text preparation and classifier predictions.
- `career_evidence.py` - O*NET mapping, skill matching and local semantic search.
- `data/onet/` - O*NET 31.1 source CSV files; `data/index/` - passages, vectors and evaluation results.
- `data/embedding/` - pinned quantized MiniLM ONNX model and tokenizer.
- `career_model_13.joblib` - trained 13-role classifier; `audit_candidate_13_mixed.py` - experimental training and evaluation.
- `data/demo_resume.pdf` - fictional demo only; no real resumes are included.

## GitHub and resume

After reviewing files and choosing a license for your own code, initialize Git in this folder, create a repository on your account and push using your preferred authentication. The `.gitignore` excludes personal PDFs, secrets and environments while retaining the fictional demo. Attribution and license notices must remain with bundled third-party data and model files. Suggested honest resume wording is in [docs/RESUME_BULLETS.md](docs/RESUME_BULLETS.md).

## Screenshots

![Analysis using the fictional demo](docs/results_screenshot.jpg)

![Occupation evidence and citations](docs/evidence_screenshot.jpg)


## Deploy to Streamlit Community Cloud

Push the repository to GitHub. In Streamlit Community Cloud choose the repository, the main branch and `app.py`; select Python 3.13 in advanced settings. The service installs `requirements.txt`. Verify the live app with the fictional demo before sharing. Uploaded PDFs are processed on the hosting server.
