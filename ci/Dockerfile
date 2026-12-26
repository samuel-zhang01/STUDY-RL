# Dependency-only preparation: no application, model, Git config or owner state.
FROM node:22.22.2-bookworm@sha256:03746f6aafd73f2da621094d5e27426225820e93bc202daea0cf1fa388c1ce09 AS node
FROM python:3.12-slim-bookworm@sha256:2ed6491b93cd49272ee6de2b5a38440c3448360322c089fc23e370722d74179d AS checks
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s /usr/local/lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s /usr/local/lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
ENV PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL=https://pypi.org/simple PIP_EXTRA_INDEX_URL= PIP_NO_INPUT=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PLAYWRIGHT_BROWSERS_PATH=/ms-playwright NPM_CONFIG_USERCONFIG=/dev/null NPM_CONFIG_GLOBALCONFIG=/tmp/npm-global-empty NPM_CONFIG_REGISTRY=https://registry.npmjs.org NPM_CONFIG_STRICT_SSL=true
RUN umask 022 && apt-get update && apt-get install -y --no-install-recommends make git build-essential ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* && touch /tmp/npm-global-empty
COPY --chmod=0644 requirements.txt requirements-llm.txt requirements-ci.txt /opt/requirements/
RUN python -m pip install --no-cache-dir 'swig==4.*' \
    && python -m pip install --no-cache-dir -r /opt/requirements/requirements-ci.txt \
    && python -m pip install --no-cache-dir -r /opt/requirements/requirements.txt -r /opt/requirements/requirements-llm.txt \
    && python -m pip check
WORKDIR /opt/ci-node
COPY --chmod=0644 package.json package-lock.json ./
RUN umask 022 && npm ci --ignore-scripts --include=dev --no-audit --no-fund \
    && npx --no-install playwright install --with-deps chromium firefox webkit \
    && chmod -R a+rX /ms-playwright
# Same upstream version/checksum as the original full-history workflow.
RUN curl --fail --silent --show-error --location --proto '=https' \
      https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz -o /tmp/gitleaks.tar.gz \
    && echo '551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb  /tmp/gitleaks.tar.gz' | sha256sum --check \
    && tar -xzf /tmp/gitleaks.tar.gz -C /usr/local/bin gitleaks && rm /tmp/gitleaks.tar.gz
WORKDIR /tmp
USER 10001:10001

# Only the browser worker needs to render the complete teaching portal.
FROM checks AS portal
USER root
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    poppler-utils texlive-latex-extra texlive-science texlive-pictures lmodern \
    && rm -rf /var/lib/apt/lists/*
# Bookworm's Pandoc 2.x leaves the Week 12 ranking macros unexpanded.
RUN curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
      https://github.com/jgm/pandoc/releases/download/3.8/pandoc-3.8-linux-amd64.tar.gz -o /tmp/pandoc.tar.gz \
    && echo '1a035c1f7d295c353f614461fa4bc13d703c0e865387d44341d1556d703de59a  /tmp/pandoc.tar.gz' | sha256sum --check \
    && tar -xzf /tmp/pandoc.tar.gz -C /usr/local/bin --strip-components=2 pandoc-3.8/bin/pandoc \
    && rm /tmp/pandoc.tar.gz
WORKDIR /opt/portal
COPY --chmod=0644 portal/package.json portal/package-lock.json ./
RUN umask 022 && npm ci --ignore-scripts --include=dev --no-audit --no-fund
WORKDIR /tmp
USER 10001:10001
