# AI and Machine Learning Projects

A notebook collection covering regression, classification, customer churn, résumé parsing, and local Spark aggregation.

## Churn Explorer

The interactive demo has cohort filters, a scenario calculator, and a methodology page with holdout metrics. It uses the repository's public Telco dataset. It collects no contact or account information.

Run locally with Python 3.11 or newer:

```sh
python -m pip install -r requirements-app.txt
python -m streamlit run app.py
```

Open http://localhost:8501. For a container launch:

```sh
docker build -t churn-explorer .
docker run --rm -p 127.0.0.1:8501:8501 churn-explorer
```

On a container host, route HTTPS traffic to container port 8501 and use `/_stcore/health` for the health check. The accompanying notebooks have their own dependency list below.

## Local setup

Install Python 3.11 and run `python -m pip install -r requirements.txt`, then `jupyter lab`. Run each notebook from its own directory. The résumé parser requires `python -m spacy download en_core_web_sm`. The PySpark example also requires a compatible Java runtime.

## Architecture

Root notebooks cover K-nearest neighbors, random forests, and regression. `Telco Customer Churn/` holds the classification notebook and CSV. `resume parser/` contains the PDF parsing notebook and keyword lists. `pyspark.ipynb` illustrates a local Spark session.

## Implementation notes

The churn notebook now stratifies the split and fits the numeric scaler on training data only. Historical notebook outputs were cleared. The Spark notebook now includes a complete grouping example. Supply a résumé PDF you have permission to process and update the notebook input path.

## Verification checklist

Run the churn notebook top to bottom and confirm each classifier produces fresh holdout metrics. Run the Spark notebook and confirm both categories total 20. Run the parser with a suitable local PDF.

## Project report

[Editable report](docs/project-report.md) · [PDF report](docs/project-report.pdf)
