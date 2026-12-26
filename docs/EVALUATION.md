# Evaluation and reproducibility

## Classifier

Model: word/bigram TF-IDF + Logistic Regression (CPU). The People dataset was pinned to revision `82242bb397d893284643c29f85d5dae082e02ad2`; Parquet SHA-256 `dd2d3b70642260b046f33034f3c19b608be5b72ad582005408d5256526490b42`. Original resume-parsing-vision revision `3c254be39d45f69c6e20bfb325b4e6ccb3b5e393`. `audit_candidate_13_mixed.py` records exact class mappings, masking, GroupShuffleSplit seeds and sample weighting. The original tests were inspected before this combined version was trained; do not call them a fresh test.

| Data | Count | Accuracy | Macro F1 | Meaning |
|---|---:|---:|---:|---|
| New-source validation | 402 | 99.8% | 0.997 | Same synthetic generator as part of training |
| New-source test | 403 | 100% | 1.000 | Same synthetic generator as part of training |
| Original-source reused test | 25 | 100% | 1.000 | Previously examined during development; same generator as other training examples |
| Manually authored fictional smoke set | 26 | 96.2% | 0.959 | Two developer-authored examples per role; not independent real data |

Fictional smoke set top-3 hit rate was 26/26. Its one top-1 error was a Data Engineer example predicted as Machine Learning Engineer. The dataset creator deliberately used role-specific vocabulary, so source-held-out accuracy can be inflated. The 13-role label crosswalk includes approximate mappings. Exact duplicates in the new data were assigned to the same split; indirect and cross-dataset near-duplicates remain possible. Meaningful accuracy on real resumes is unknown.

## Retrieval

The index contains 197 occupation descriptions, task statements and in-demand software chunks from the eight O*NET 31.1 occupation codes in `ROLE_CODES`. Passage vectors are local 384-dimensional embeddings from the pinned Apache-2.0 `sentence-transformers/all-MiniLM-L6-v2` quantized ONNX artifact. Similarity is cosine; the app filters to the chosen mapped occupation and applies a heuristic 0.25 cutoff. This cutoff is not a calibrated abstention guarantee.

`retrieval_eval.json` contains 16 manually written occupation-intent queries; `evaluate_retrieval.py` searches all indexed occupations and checks whether any of the top five passages has an expected occupation code. Hit@5=1.000, MRR@5=0.938. This does not evaluate passage-level relevance, coverage of real user questions, or the user-facing scoped search separately; the developer wrote both the queries and expected codes.

## Reproducing

Run the commands in README. To retrain, install `requirements-training.txt`, get the data at the revisions above, and run `audit_candidate_13_mixed.py --help`. The original dataset's train/test files and the People Parquet must be supplied explicitly. Do not treat the included test set as pristine after model changes; collect a fresh independently labeled real-resume evaluation set, with consent and privacy controls.
