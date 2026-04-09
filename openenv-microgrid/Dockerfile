FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and openenv spec
COPY openenv.yaml .
COPY server/ ./server/

# OpenEnv requires environments to listen on 8080 by default
EXPOSE 8080

RUN pip install openenv-core uvicorn

# We start the OpenEnv server module 
CMD ["uvicorn", "server.env:app", "--host", "0.0.0.0", "--port", "8080"]
