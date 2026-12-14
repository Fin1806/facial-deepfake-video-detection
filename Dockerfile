# Face-swap video detector for a Hugging Face Docker Space (CPU). Also runs locally:
#   docker build -t faceswap-scan . && docker run -p 7860:7860 faceswap-scan
FROM python:3.12-slim

# OpenCV needs libGL and GLib at import time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    HOST=0.0.0.0 \
    PORT=7860 \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small; the rest comes from requirements.txt.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user deepfake ./deepfake
# Bake the 1.22 GB GenD base and the RetinaFace weights into the image.
RUN python -m deepfake.prefetch

COPY --chown=user . .
EXPOSE 7860
CMD ["python", "app.py"]
