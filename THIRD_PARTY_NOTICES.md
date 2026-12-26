# Third-party data and model notices

## O*NET 31.1 Database

This project includes information from the O*NET 31.1 Database by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). O*NET® is a trademark of USDOL/ETA. CareerLens modified the information by selecting occupations and records, grouping software examples, deriving skill aliases and mappings, and embedding/indexing text. USDOL/ETA has not approved, endorsed or tested these modifications.

Source: https://www.onetcenter.org/database.html and https://www.onetcenter.org/license_db.html . Unmodified downloaded files in `data/onet/`: occupation_data.csv, task_statements.csv and software_skills.csv. The mapping and index derived from these files are in `career_evidence.py` and `data/index/`.

## MiniLM embedding model

`sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Apache License 2.0: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 . The original repository's `onnx/model_quint8_avx2.onnx` and `tokenizer.json` are bundled unchanged. Model card and Apache license text are in `licenses/`.

## Synthetic training datasets

- `akzaidan/People`, revision `82242bb397d893284643c29f85d5dae082e02ad2`, dataset card declares MIT: https://huggingface.co/datasets/akzaidan/People . Filtered role labels, extracted selected fields, removed known role names, split by normalized input and applied weighting. Dataset is not bundled; card is included.
- `sukhrobnurali/resume-parsing-vision`, revision `3c254be39d45f69c6e20bfb325b4e6ccb3b5e393`, CC BY 4.0: https://huggingface.co/datasets/sukhrobnurali/resume-parsing-vision and https://creativecommons.org/licenses/by/4.0/ . The creator requests attribution to the dataset and companion model https://huggingface.co/sukhrobnurali/qwen3vl-resume-parser . Selected roles and fields, masked role names, and used the data to train/evaluate the classifier. Dataset is not bundled; card is included.

Dependencies have their own licenses. These notices do not choose a license for the CareerLens application code.
