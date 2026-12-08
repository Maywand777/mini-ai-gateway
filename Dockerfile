FROM python:3.12-slim

WORKDIR /srv
ENV HF_HOME=/srv/hf PYTHONUNBUFFERED=1

# CPU-only PyTorch: much smaller than the default GPU build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Dependencies first, so Docker can reuse this layer when only the code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Put the model inside the image, so a new container does not download it at start.
RUN python -c "from app.model import get_model; get_model()"
ENV HF_HUB_OFFLINE=1

# Do not run the service as root.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
