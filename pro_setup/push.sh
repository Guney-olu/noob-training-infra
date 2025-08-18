gcloud auth configure-docker us-central1-docker.pkg.dev

export PROJECT_ID=$(gcloud config get-value project)
export IMAGE_REPO="us-central1-docker.pkg.dev/${PROJECT_ID}/ml-images"
export PYTORCH_IMAGE_TAG="mnist-trainer-pytorch:v1"

docker build -f Dockerfile.pytorch -t ${IMAGE_REPO}/${PYTORCH_IMAGE_TAG} .

docker push ${IMAGE_REPO}/${PYTORCH_IMAGE_TAG}