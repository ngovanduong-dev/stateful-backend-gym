FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        tzdata \
        libfaketime \
        git \
        postgresql-client \
        curl \
        ca-certificates \
    && mkdir -p /usr/local/lib/sbg /opt/sbg \
    && libfaketime_path="$(find /usr/lib -name 'libfaketimeMT.so.1' | head -n 1)" \
    && test -n "${libfaketime_path}" \
    && ln -sf "${libfaketime_path}" /usr/local/lib/sbg/libfaketimeMT.so.1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 1000 sbg \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash sbg

COPY requirements.lock /opt/sbg/requirements.lock
RUN pip install --no-cache-dir -r /opt/sbg/requirements.lock

COPY entrypoint.sh /usr/local/bin/sbg-entrypoint.sh
RUN chmod 0755 /usr/local/bin/sbg-entrypoint.sh

WORKDIR /workspace
USER 1000:1000

ENTRYPOINT ["/usr/local/bin/sbg-entrypoint.sh"]
