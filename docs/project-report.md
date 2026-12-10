# AI and Machine Learning Projects

A notebook collection covering regression, classification, customer churn, résumé parsing, and local Spark aggregation.

## Local setup

Install Python 3.11 and run `python -m pip install -r requirements.txt`, then `jupyter lab`. Run each notebook from its own directory. The résumé parser requires `python -m spacy download en_core_web_sm`. The PySpark example also requires a compatible Java runtime.

## Architecture

Root notebooks cover K-nearest neighbors, random forests, and regression. `Telco Customer Churn/` holds the classification notebook and CSV. `resume parser/` contains the PDF parsing notebook and keyword lists. `pyspark.ipynb` illustrates a local Spark session.

## Implementation notes

The churn notebook now stratifies the split and fits the numeric scaler on training data only. Historical notebook outputs were cleared. The Spark notebook now includes a complete grouping example. Supply a résumé PDF you have permission to process and update the notebook input path.

## Deployable demo

The Churn Explorer adds cohort comparisons, on-demand scenario estimates, and holdout evaluation. A cached logistic regression pipeline trains from the bundled Telco dataset. Scenario inputs stay in the browser session. The Docker image runs Streamlit on port 8501.

See the [project README](../README.md) for launch steps.

## Verification checklist

Run the churn notebook top to bottom and confirm each classifier produces fresh holdout metrics. Run the Spark notebook and confirm both categories total 20. Run the parser with a suitable local PDF.
