FROM python:3.9

# 1. Create a non-root user
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# 2. Copy files and install
COPY --chown=user . $HOME/app
RUN pip install --no-cache-dir -r requirements.txt

# --- FIX: ADD THIS LINE ---
# This ensures Python can see the 'src' folder as a package
ENV PYTHONPATH=$HOME/app

# 3. Use Port 7860 (Hugging Face default)
EXPOSE 7860

# 4. Start the app on port 7860
# Start gunicorn and explicitly add the current directory to the python path
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--pythonpath", ".", "app:app"]