# The tools every pipeline task needs (environment.yml), plus this package.
#   docker build -t haplodose:dev .
#   nextflow run . -profile test,docker
FROM mambaorg/micromamba:2.3.3

COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml /tmp/environment.yml
# procps-ng gives `ps`, which Nextflow uses inside a container to record what each task used.
# curl fetches the sample labels in FETCH_REGION.
RUN micromamba install -y -n base -f /tmp/environment.yml && \
    micromamba install -y -n base -c conda-forge procps-ng curl && \
    micromamba clean --all --yes

# Nextflow can start a task without the image's usual activation step, so the tools go on PATH directly.
ENV PATH=/opt/conda/bin:$PATH
# Tasks run as the user who started Nextflow, who has no home folder in the image: give matplotlib a place to write.
ENV MPLCONFIGDIR=/tmp/matplotlib

COPY --chown=$MAMBA_USER:$MAMBA_USER . /opt/haplodose
RUN pip install --no-deps /opt/haplodose
