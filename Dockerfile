FROM python:3.10-slim

# ROCm support (for AMD GPU)
# Install ROCm libs if targeting AMD GPUs
# RUN apt-get update && apt-get install -y rocm-libs

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install -e .

EXPOSE 8000
EXPOSE 9090

CMD ["inferkit", "serve", "--config", "configs/default.yaml"]
