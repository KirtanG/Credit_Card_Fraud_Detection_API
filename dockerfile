FROM python:3.11-slim

# Copy the 'uv' binary from the official Astral image
COPY --from=ghcr.io/astral-sh/uv:0.4.15 /uv /bin/uv

WORKDIR /app

# Copy project file
COPY pyproject.toml .

# Install dependencies using uv into the system Python environment
# --system: installs into the default python environment
# --no-cache: keeps the image size small
RUN uv pip install --system --no-cache -r pyproject.toml

# Copy the rest of the application code
COPY . .

# Expose port
EXPOSE 8000

# Define environment variable
ENV ARTIFACTS_DIR=models

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]