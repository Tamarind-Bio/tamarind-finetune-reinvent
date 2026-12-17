# REINVENT4 finetuning on Tamarind. Public base only; every weight is baked here because the run has no network.
#
# Upstream: MolecularAI/REINVENT4 (Apache-2.0), commit 0f075b349ed22015e0406350c6f426701bb0815d = tag v4.9 = 4.9.34,
# the version the built-in tool runs. The built-in image carries ONE Tamarind patch to it (patches/inception_gpu.patch,
# two GPU/CPU device fixes in the inception memory); it is applied here.
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# libxrender1 / libxext6 / libsm6: RDKit's Chem.Draw (used by the transfer-learning report) loads libXrender.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl patch libxrender1 libxext6 libsm6 \
    && rm -rf /var/lib/apt/lists/*

# REINVENT4 from the pinned commit, patched, installed exactly as its install.py does for CUDA 12.6
# (`pip install ".[bitbirch]" --extra-index-url https://download.pytorch.org/whl/cu126`; the bitbirch extra backs the
# BitBirchDiversityFilter). The source lives outside /app, which the uploaded source replaces at run time.
ARG REINVENT4_SHA=0f075b349ed22015e0406350c6f426701bb0815d
COPY patches/ /opt/patches/
RUN mkdir -p /opt/reinvent4-src \
    && curl -fsSL "https://github.com/MolecularAI/REINVENT4/archive/${REINVENT4_SHA}.tar.gz" \
        | tar xz -C /opt/reinvent4-src --strip-components=1 \
    && cd /opt/reinvent4-src \
    && patch -p1 < /opt/patches/inception_gpu.patch \
    && pip install ".[bitbirch]" --extra-index-url https://download.pytorch.org/whl/cu126 \
    && python -c "import reinvent.version as v; assert v.__version__ == '4.9.34', v.__version__; print(v.__version__)" \
    && reinvent --help > /dev/null \
    && cd / && rm -rf /opt/reinvent4-src

# What this repo's own code needs: tomli_w (the TOML writer the generator uses) and the Tamarind SDK from the pinned
# commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset).
RUN pip install \
        tomli_w==1.2.0 \
        https://github.com/Tamarind-Bio/tamarind-cli/archive/554fe2fa18afdbae9002a812851482837d033a8c.tar.gz

# Prior models, baked at /opt/reinvent/priors (REINVENT_PRIOR_DIR). Same files and md5 sums as the built-in image:
# the four "standard" priors from the REINVENT4 v4.5.11 tag, the PubChem priors and pepinvent from the REINVENT4
# prior-model release (Zenodo record 20701824, Apache-2.0). Those five are fetched from this repository's `priors`
# branch, a byte-identical mirror at a pinned commit, because some networks block zenodo.org. Every file is
# md5-checked against the Zenodo release, so a moved or replaced file fails the build instead of shipping different
# weights.
RUN mkdir -p /opt/reinvent/priors && cd /opt/reinvent/priors \
    && GH="https://raw.githubusercontent.com/MolecularAI/REINVENT4/v4.5.11/priors" \
    && ZEN="https://raw.githubusercontent.com/Tamarind-Bio/tamarind-finetune-reinvent/f79745cc22dd5ea8ba2103a73003a1a80d0550be" \
    && printf '%s\n' \
        "$GH/reinvent.prior f268eb072f4fca69ca9434768d3cd461" \
        "$GH/mol2mol_medium_similarity.prior 78b75e478bfd7dcccee8ece010bc0b07" \
        "$GH/libinvent.prior fea30c293909216fe183bb0d1b7ca432" \
        "$GH/linkinvent.prior 65af13963aa2bf80fc941c0400288c8e" \
        "$ZEN/reinvent_pubchem.prior 75052d5e93b2470e9c6684d369704f5f" \
        "$ZEN/pubchem_ecfp4_with_count_with_rank_reinvent4_dict_voc.prior 97a16081c3b5897b9e900d2f448e0bf6" \
        "$ZEN/libinvent_transformer_pubchem.prior 347a89797dde6876fbf040c5df4e3b9b" \
        "$ZEN/linkinvent_transformer_pubchem.prior d4caa92a6e20c9337603738b039f903e" \
        "$ZEN/pepinvent.prior 550a19d0fa55f087c17d47207d51a899" \
    | while read -r url md5; do \
        f=$(basename "$url"); \
        curl -fsSL --retry 5 --retry-delay 10 "$url" -o "$f" || { echo "FAILED to fetch $f"; exit 1; }; \
        echo "$md5  $f" | md5sum -c - || exit 1; \
      done \
    && ls -la /opt/reinvent/priors

ENV REINVENT_PRIOR_DIR=/opt/reinvent/priors

WORKDIR /app
COPY . /app
