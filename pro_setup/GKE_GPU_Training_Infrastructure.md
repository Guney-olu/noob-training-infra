# GKE GPU Training Infrastructure for Beginners (PRO TUT)
This repository provides a step-by-step guide to setting up a scalable machine learning training infrastructure on Google Kubernetes Engine (GKE) using NVIDIA T4 GPUs. We will build a GKE cluster, configure a dedicated GPU node pool, and run a sample PyTorch training job.

## 1. Setup Your Environment

```bash
export PROJECT_ID="your-gcp-project-id"
gcloud config set project $PROJECT_ID

export CLUSTER_ZONE="us-central1-a"
```

## 2. Create the GKE Cluster
First, create the cluster with a small, cheap default node pool for Kubernetes system pods.

```bash
gcloud container clusters create ml-training-cluster     --zone=$CLUSTER_ZONE     --machine-type=e2-medium     --num-nodes=1
```

## 3. Add the GPU Node Pool
Now, add a dedicated node pool with two NVIDIA T4 GPUs per node. We "taint" these nodes so that only pods explicitly asking for GPUs will run on them.

```bash
gcloud container node-pools create t4-gpu-pool     --cluster=ml-training-cluster     --zone=$CLUSTER_ZONE     --machine-type=n1-standard-8     --num-nodes=1     --accelerator type=nvidia-tesla-t4,count=2     --node-taints=nvidia.com/gpu=present:NoSchedule
```

## 4. Configure kubectl
Connect your local kubectl to the new GKE cluster.

```bash
gcloud container clusters get-credentials ml-training-cluster --zone=$CLUSTER_ZONE
```

## 5. Package the PyTorch Training Code
We will containerize a simple MNIST training script.

### a. Create a Docker Artifact Registry repository:
```bash
gcloud artifacts repositories create ml-images     --repository-format=docker     --location=us-central1
```

### b. Configure Docker credentials:
```bash
gcloud auth configure-docker us-central1-docker.pkg.dev
```

### c. Build and push the image:
(Ensure you have the `train_pytorch.py` and `Dockerfile.pytorch` files from the tutorial in your directory).

```bash
# Define image name
export IMAGE_REPO="us-central1-docker.pkg.dev/${PROJECT_ID}/ml-images"
export PYTORCH_IMAGE_TAG="mnist-trainer-pytorch:v1"

# Build and push
docker build -f Dockerfile.pytorch -t ${IMAGE_REPO}/${PYTORCH_IMAGE_TAG} .
docker push ${IMAGE_REPO}/${PYTORCH_IMAGE_TAG}
```

## 6. Deploy the Training Job

```bash
kubectl apply -f training-job-pytorch.yaml
```

### Find your pod's name
```bash
kubectl get pods
```

### Run to see the training logs
```bash
./watch.sh
```

