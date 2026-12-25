FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip setuptools wheel

RUN git clone --depth 1 \
    https://github.com/salute-developers/GigaAM.git \
    /opt/GigaAM

RUN python -m pip install -e /opt/GigaAM

RUN python -m pip install \
    flask \
    gunicorn

WORKDIR /service

COPY app.py /service/app.py

EXPOSE 8000

CMD ["gunicorn", "--workers", "1", "--threads", "1", "--timeout", "900", "--bind", "0.0.0.0:8000", "app:app"]
