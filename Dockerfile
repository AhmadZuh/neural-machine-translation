# Dockerfile - packages the translator app into a container.
#
# The point of this file is reproducibility. It describes the exact environment
# my app needs, including the Python version, installed libraries, copied files
# and startup command, so it runs the same way locally and on the hosting
# platform.

# Starting from the slim Python 3.11 image rather than the full Python image.
# The slim image leaves out development tools and documentation that the running
# app does not need, which keeps the final image smaller and makes deployment
# faster.
#
# I pinned Python 3.11 because it matches the environment used for this project.
# I deliberately do not force linux/amd64 here. Docker can now build natively on
# my Apple Silicon Mac, while the hosting platform can build the same Dockerfile
# for its own architecture. This avoids running the local container through slow
# architecture emulation.
FROM python:3.11-slim

# All application files live in /app inside the container.
# Setting the working directory means later COPY, RUN and CMD instructions can
# use clean relative paths instead of repeating /app every time.
WORKDIR /app

# Environment settings for running Python and TensorFlow inside a container:
#
# PYTHONDONTWRITEBYTECODE stops Python creating .pyc cache files. A container is
# rebuilt from the image whenever needed, so those local cache files are not
# useful here.
#
# PYTHONUNBUFFERED makes print statements appear in the Docker and Render logs
# immediately instead of waiting in a buffer. This is important for seeing model
# loading messages and translation errors while debugging.
#
# TF_CPP_MIN_LOG_LEVEL hides TensorFlow's non-essential startup information so
# the logs stay focused on messages that actually help diagnose the app.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

# Copying requirements.txt before the rest of the project is intentional.
# Docker caches each build step. The dependency installation is the slowest
# stage, especially because TensorFlow is large, so Docker can reuse that stage
# when I edit app.py, HTML or CSS without changing requirements.txt.
COPY requirements.txt .

# Installing the exact Python dependencies needed by the app.
# --no-cache-dir prevents pip from keeping downloaded package archives inside the
# image after installation, because those archives would only increase the image
# size and are never used while the app is running.
RUN pip install --no-cache-dir -r requirements.txt

# Copying the application after the dependencies are installed.
# This includes app.py, translator.py, the model artifacts, templates and static
# files. Unnecessary local files are filtered out separately by .dockerignore.
COPY . .

# Documenting that the application listens on port 5000 inside the container.
# EXPOSE does not publish the port by itself. When I run locally, the -p option
# maps a Mac port such as 5001 to this internal port.
EXPOSE 5000

# Starting the Flask application through Gunicorn rather than Flask's built-in
# development server.
#
# The command uses "sh -c" because the hosting platform supplies its own PORT
# environment variable at runtime. ${PORT:-5000} uses that assigned value and
# falls back to port 5000 when I run the container locally.
#
# exec replaces the temporary shell with Gunicorn, allowing Ctrl+C, Docker stop
# and hosting-platform shutdown signals to reach the server correctly.
#
# --bind 0.0.0.0 accepts connections from outside the container. Binding only to
# 127.0.0.1 would make the app unreachable from the browser.
#
# --workers 1 keeps only one loaded copy of TensorFlow and the translation model
# in memory. Multiple workers would load separate copies and could exceed the
# memory available on a free hosting service.
#
# --threads 1 keeps model inference simple and avoids multiple translations
# entering the same TensorFlow model at exactly the same time.
#
# --timeout 120 gives the model enough time to load during startup without
# Gunicorn killing and restarting the worker after its default timeout.
#
# The access and error logs are written to standard output and standard error so
# they appear directly in Docker Desktop and the hosting platform's log viewer.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 1 --timeout 120 --access-logfile - --error-logfile - app:app"]
