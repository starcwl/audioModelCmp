# Linux/amd64 manifest, not a floating tag.
FROM python:3.12.16-slim-trixie@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217
# A dated, signed Debian archive fixes the complete apt package graph.
RUN rm -f /etc/apt/sources.list /etc/apt/sources.list.d/*.sources && \
    printf '%s\n' \
      'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20261216T000000Z/ trixie main' \
      'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/20261216T000000Z/ trixie-security main' \
      > /etc/apt/sources.list && \
    apt-get -o Acquire::Retries=3 update && \
    apt-get install -y --no-install-recommends ffmpeg curl bzip2 libgomp1 libsndfile1 && \
    rm -rf /var/lib/apt/lists/*
ENV AUDIOCMP_NO_SYSTEM_INSTALL=1
WORKDIR /work
