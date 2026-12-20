FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir mediapipe==0.10.21 numpy==1.26.4 opencv-contrib-python==4.11.0.86 sentencepiece six msgpack pyzmq
WORKDIR /app
RUN mkdir -p third_party/lipflow/models/vsr && cd third_party/lipflow/models && \
    curl -fsSL --retry 3 https://huggingface.co/Amanvir/LRS3_V_WER19.1/resolve/main/model.json -o vsr/model.json && \
    curl -fsSL --retry 3 https://huggingface.co/Amanvir/LRS3_V_WER19.1/resolve/main/model.pth -o vsr/model.pth && \
    curl -fsSL --retry 3 https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task -o face_landmarker.task
COPY . .
ENV BIND=0.0.0.0 HOME=/tmp ONEDNN_PRIMITIVE_CACHE_CAPACITY=1 OPENCV_IO_MAX_IMAGE_PIXELS=350000
USER 1000
CMD ["python","-B","server.py"]
