# A Hugging Face Space (Docker SDK) that runs `deltapack serve`: the chat page,
# with a base model and its deltas, on the free CPU hardware.
FROM python:3.12-slim

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir "deltapack[torch]==0.5.0"

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
WORKDIR /home/user

# Deltas to serve ([NAME=]org/repo, space-separated), as uploaded with
# `deltapack push`: their base is found and downloaded at start. Replace the
# example names here, or set a Space variable of the same name.
ENV DELTAPACK_MODELS="YOUR-NAME/Qwen2.5-0.5B-Instruct-abliterated-v3-deltapack python=YOUR-NAME/qwen2.5-0.5b-instruct-python-lora-deltapack"
ENV DELTAPACK_MAX_TOKENS=512

EXPOSE 7860
CMD deltapack serve $DELTAPACK_MODELS --host 0.0.0.0 --port 7860 --max-tokens $DELTAPACK_MAX_TOKENS
