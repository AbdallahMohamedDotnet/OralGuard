FROM python:3.12-slim AS base
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
COPY runtime.txt .
RUN pip install --no-cache-dir -r runtime.txt
FROM base AS demo
COPY src/ src/
COPY fonts/ fonts/
COPY models/weights.npz models/tfidf_vectorizer.pkl models/
COPY demo.py index.html ./
EXPOSE 8501
CMD ["python","demo.py"]
FROM base AS train
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
CMD ["python","-m","src.train"]
