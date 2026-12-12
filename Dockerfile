# Content library — remote MCP server (any container host behind HTTPS)
FROM python:3.12-slim

WORKDIR /app

# Serving deps only (no PyMuPDF needed at query time — search uses sqlite + the prebuilt index).
RUN pip install --no-cache-dir \
      "mcp>=1.2,<2" \
      "sentence-transformers>=2.2" \
      "scikit-learn>=1.3" \
      "numpy>=1.24"

# Bake the MiniLM model into the image so startup/queries are offline + fast.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# OAuth client/token store on a persistent volume (mount a persistent volume at /data).
ENV CVC_AUTH_DB=/data/auth.db
RUN mkdir -p /data

COPY scripts/ ./scripts/
COPY mcp_server.py mcp_auth.py ./
COPY index/ ./index/

# PORT + RAILWAY_PUBLIC_DOMAIN are injected by Railway at runtime; mcp_server.py reads them.
CMD ["python", "mcp_server.py", "--base", "/app/index"]
