FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
RUN useradd --create-home app
COPY app.py ./
COPY ["Telco Customer Churn/WA_Fn-UseC_-Telco-Customer-Churn.csv", "Telco Customer Churn/"]
USER app
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
