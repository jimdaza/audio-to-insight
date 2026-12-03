# =============================================================================
#  audio-to-insight for the Linux VM: Debian, CPU only (docs/VM.md;
#  docs/design/LINUX-VM.md). One image holds the program, its Python
#  environments, ffmpeg and rclone; models and working data live outside it,
#  in the system folder (a bind mount), settings in the settings folder.
#
#  Built only by `scripts/vm.sh build`, from the committed code (git
#  archive, with a VERSION file naming the commit), never from a working
#  folder: nothing untracked (.env, recordings) can enter the image.
#
#  Every input is pinned (CLAUDE.md, hard rule 6):
#    the base image by digest; Debian's packages by a snapshot date
#    (snapshot.debian.org: a rebuild next year gets the same files);
#    uv and rclone by version and SHA-256; Python by patch release (uv
#    checks each download); every Python package by version and hash
#    (requirements/*.linux.lock.txt, the Mac's versions; build tools in
#    requirements/build.linux.lock.txt).
# =============================================================================

# Debian 13 (trixie), as of 2026-10-27.
ARG BASE=debian:trixie-slim@sha256:f6b08b09a05725f9431502d3b5714f5c4576e82c1a84fa1debe0c24a7e0c3ec4

# -- Debian's packages, from the snapshot of the base image's day ---------------
FROM ${BASE} AS base
# "none": Debian's live mirrors instead (if snapshot.debian.org cannot be
# reached); the image then records the versions it got (make doctor).
ARG DEBIAN_SNAPSHOT=20261027T000000Z
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8
RUN set -eu; \
    if [ "$DEBIAN_SNAPSHOT" != none ]; then \
      for repo in debian:trixie+trixie-updates debian-security:trixie-security; do \
        printf 'Types: deb\nURIs: http://snapshot.debian.org/archive/%s/%s\nSuites: %s\nComponents: main\nSigned-By: /usr/share/keyrings/debian-archive-keyring.gpg\n\n' \
          "${repo%%:*}" "$DEBIAN_SNAPSHOT" "$(echo "${repo#*:}" | tr + ' ')"; \
      done > /etc/apt/sources.list.d/debian.sources; \
    fi; \
    printf 'Acquire::Retries "5";\nAcquire::Check-Valid-Until "false";\nAPT::Install-Recommends "false";\n' \
      > /etc/apt/apt.conf.d/80audio-to-insight; \
    apt-get update; \
    apt-get install -y ffmpeg libsndfile1 ca-certificates curl tini; \
    rm -rf /var/lib/apt/lists/*

# -- uv, Python and the environments ----------------------------------------------
FROM base AS build
RUN set -eu; apt-get update; \
    apt-get install -y build-essential unzip zlib1g-dev libbz2-dev liblzma-dev; \
    rm -rf /var/lib/apt/lists/*
COPY vm/with-ca.sh /usr/local/bin/with-ca
# uv from PyPI (the host every build needs anyway), checked against its hash.
ARG UV_VERSION=0.11.32
ARG UV_SHA256=3da76cd4e2697de30928b8a8524bd39183ac1e08cb7e72833807c022b7cba6c4
RUN --mount=type=secret,id=ca set -eu; \
    wheel="uv-${UV_VERSION}-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"; \
    with-ca curl -fsSL --retry 5 -o /tmp/uv.whl \
      "https://files.pythonhosted.org/packages/py3/u/uv/${wheel}"; \
    echo "${UV_SHA256}  /tmp/uv.whl" | sha256sum -c -; \
    mkdir -p /opt/audio-to-insight/bin; \
    unzip -q -j /tmp/uv.whl "uv-${UV_VERSION}.data/scripts/uv" -d /opt/audio-to-insight/bin; \
    chmod 0755 /opt/audio-to-insight/bin/uv; rm /tmp/uv.whl; \
    /opt/audio-to-insight/bin/uv --version
ENV PATH=/opt/audio-to-insight/bin:$PATH \
    UV_PYTHON_INSTALL_DIR=/opt/audio-to-insight/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1
# The pipeline in Python 3.11, its side environments in 3.12, as on the Mac.
ARG PYTHON_PIPELINE=3.11.15
ARG PYTHON_SIDE=3.12.13
RUN --mount=type=secret,id=ca with-ca uv python install "${PYTHON_PIPELINE}" "${PYTHON_SIDE}"
COPY requirements/ /tmp/requirements/
COPY scripts/paths.sh /tmp/paths.sh
# Each environment exactly as locked: every file's hash checked, nothing
# beyond the lock (--no-deps), torch's CPU build, the build tools pinned.
RUN --mount=type=secret,id=ca set -eu; \
    . /tmp/paths.sh; \
    envs=/opt/audio-to-insight/envs; \
    make_env() { \
      uv venv -q --python "$2" "$envs/$1"; \
      with-ca uv pip install --python "$envs/$1/bin/python" --require-hashes \
        --no-deps --torch-backend cpu \
        --build-constraints /tmp/requirements/build.linux.lock.txt \
        -r "/tmp/requirements/$3.linux.lock.txt"; \
      lock_hash "/tmp/requirements/$3.linux.lock.txt" > "$envs/$1/.lock-id"; \
    }; \
    make_env venv "${PYTHON_PIPELINE}" pipeline; \
    make_env venv-lid "${PYTHON_SIDE}" lid; \
    make_env venv-omnilingual "${PYTHON_SIDE}" omnilingual; \
    "$envs/venv/bin/whisperx" --help > /dev/null; \
    "$envs/venv-lid/bin/python" -c "import speechbrain, faster_whisper"; \
    "$envs/venv-omnilingual/bin/python" -c "import fairseq2n, omnilingual_asr"

# NLTK's sentence splitter (punkt_tab), which whisperx's word alignment
# needs, in the image instead of fetched at the first alignment: NLTK 3.9
# refuses to download through a proxy, and whisperx then skips word timing
# without a word (2026-10-29). Pinned to an nltk_data commit and its hash.
ARG PUNKT_COMMIT=550b6625bcef1f2abff2ff770a5a0d272c9c6b2a
ARG PUNKT_SHA256=e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106
RUN --mount=type=secret,id=ca set -eu; \
    with-ca curl -fsSL --retry 5 -o /tmp/punkt_tab.zip \
      "https://raw.githubusercontent.com/nltk/nltk_data/${PUNKT_COMMIT}/packages/tokenizers/punkt_tab.zip"; \
    echo "${PUNKT_SHA256}  /tmp/punkt_tab.zip" | sha256sum -c -; \
    mkdir -p /opt/audio-to-insight/nltk_data/tokenizers; \
    unzip -q /tmp/punkt_tab.zip -d /opt/audio-to-insight/nltk_data/tokenizers; \
    rm /tmp/punkt_tab.zip; \
    NLTK_DATA=/opt/audio-to-insight/nltk_data /opt/audio-to-insight/envs/venv/bin/python -c \
      "from nltk.data import load; load('tokenizers/punkt_tab/german.pickle')"

# rclone, pinned and checked (the Mac's RCLONE_PIN in scripts/native.sh). Not
# named RCLONE_*: rclone reads every such variable as a flag.
ARG PIN_RCLONE=1.68.2
ARG SHA256_RCLONE=0e6fa18051e67fc600d803a2dcb10ddedb092247fc6eee61be97f64ec080a13c
RUN --mount=type=secret,id=ca set -eu; \
    name="rclone-v${PIN_RCLONE}-linux-amd64"; \
    with-ca curl -fsSL --retry 5 -o /tmp/rclone.zip \
      "https://downloads.rclone.org/v${PIN_RCLONE}/${name}.zip"; \
    echo "${SHA256_RCLONE}  /tmp/rclone.zip" | sha256sum -c -; \
    unzip -q -j /tmp/rclone.zip "${name}/rclone" -d /opt/audio-to-insight/bin; \
    chmod 0755 /opt/audio-to-insight/bin/rclone; rm /tmp/rclone.zip; \
    /opt/audio-to-insight/bin/rclone version | head -1 | grep -q "v${PIN_RCLONE}$"

# -- The image ------------------------------------------------------------------
FROM base
# The pipeline's own user: never root. The system and settings folders on
# the VM belong to it (scripts/vm.sh).
RUN groupadd --gid 10001 a2i \
 && useradd --uid 10001 --gid 10001 --no-create-home \
      --home-dir /srv/audio-to-insight/system/home --shell /usr/sbin/nologin a2i
COPY --from=build /opt/audio-to-insight /opt/audio-to-insight
# The program, read only for the pipeline's user.
COPY . /srv/audio-to-insight/app
ENV AUDIO_TO_INSIGHT_TOP=/srv/audio-to-insight \
    AUDIO_TO_INSIGHT_ENVS=/opt/audio-to-insight/envs \
    AUDIO_TO_INSIGHT_RUNTIME=docker-linux \
    PATH=/opt/audio-to-insight/envs/venv/bin:/opt/audio-to-insight/bin:/usr/local/bin:/usr/bin:/bin \
    PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
WORKDIR /srv/audio-to-insight/app
# tini: signals reach the pipeline (docker stop is a clean stop), and the
# processes it starts are reaped.
ENTRYPOINT ["/usr/bin/tini", "--", "/bin/bash", "/srv/audio-to-insight/app/scripts/container.sh"]
CMD ["run"]
