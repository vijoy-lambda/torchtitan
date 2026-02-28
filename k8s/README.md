# Kubernetes (Trainer v2)

Training runs in namespace **`llms-exp`** using Kubeflow Trainer v2 (TrainJob + ClusterTrainingRuntime).

## 0. Create the namespace (once)

If the `llms-exp` namespace does not exist:

```bash
kubectl apply -f k8s/trainer/namespace.yaml
```

Or: `kubectl create namespace llms-exp`

## Prerequisites

- Cluster with Trainer v2 installed (`trainjobs.trainer.kubeflow.org`, `clustertrainingruntimes.trainer.kubeflow.org`).
- GPU nodes with taint `nvidia.com/gpu=true:NoSchedule` (or no taint). The runtime template includes a toleration for this taint.
- Container image: **`nvcr.io/nvidia/pytorch:25.01-py3`** (or a similar NGC tag with PyTorch 2.2+). torchtitan expects the modern DTensor API (DeviceMesh, distribute_module, placement_types); older images (e.g. 24.01) can trigger `ModuleNotFoundError`/`ImportError`. The entrypoint clones the repo and installs deps; it uses the image's torch when CUDA is available. For a private registry, add `imagePullSecrets` to the runtime template.

## 1. Create the ConfigMap

Create the job ConfigMap in `llms-exp` with the training config and the entrypoint script (script runs pip install at start, then torchrun):

```bash
kubectl create configmap torchtitan-job-config -n llms-exp \
  --from-file=config.toml=./configs/<flavor>.toml \
  --from-file=entrypoint.sh=./k8s/trainer/entrypoint.sh
```

Example:

```bash
kubectl create configmap torchtitan-job-config -n llms-exp \
  --from-file=config.toml=./configs/llama3_8b-8xb200-8k.toml \
  --from-file=entrypoint.sh=./k8s/trainer/entrypoint.sh
```

To change config, delete and recreate the ConfigMap, or use a different name and update the runtime to reference it.

**Tokenizer / HuggingFace assets:** The config references a tokenizer path (e.g. `./assets/hf/Llama-3.1-8B`). Either:

1. **Download in-cluster:** Create the `hf-token` secret in `llms-exp` and set `HF_REPO_ID` in the runtime (default `meta-llama/Llama-3.1-8B` for 8B). The entrypoint will download the tokenizer before training. See `k8s/trainer/secret-hf-token.yaml.example` for a template; the usual command:
   ```bash
   kubectl create secret generic hf-token -n llms-exp --from-literal=HF_TOKEN=<your-hf-token>
   ```
   For other configs (e.g. 70B), set `HF_REPO_ID` in the runtime to e.g. `meta-llama/Llama-3.1-70B`. The single-node runtime references this secret; add the same `HF_TOKEN`/`HF_REPO_ID` env to the multi-node runtime if you use in-cluster download there.

2. **Mount existing assets:** Mount a volume with the tokenizer at the path your config expects (e.g. `assets/hf/Llama-3.1-8B`).

## 2. Apply the ClusterTrainingRuntime(s)

Apply both once:

```bash
kubectl apply -f k8s/trainer/clustertrainingruntime-torchtitan.yaml
kubectl apply -f k8s/trainer/clustertrainingruntime-torchtitan-multi.yaml
```

| Runtime                      | Replicas | Use case        | TrainJob file                                      |
|-----------------------------|----------|------------------|----------------------------------------------------|
| `torchtitan-torchrun`        | 1        | 8B, 1×8 GPUs     | trainjob-single-llama3-8b-8xb200-8k.yaml           |
| `torchtitan-torchrun-multi`  | 1 (mlPolicy.numNodes: 2) | 70B, 2×8 GPUs | trainjob-llama3-70b-16xb200-8k.yaml |

The cluster's admission webhook requires `replicatedJobs[].replicas` to be 1. The multi-node runtime sets `mlPolicy.numNodes: 2`; if your Trainer controller uses that for scaling, it may create 2 pods.

## 3. Run a TrainJob

**Important:** Create the ConfigMap with the **matching config** for the job you're running (see step 1). Then apply the TrainJob.

```bash
# Single-node (1 pod, 8 GPUs) — ConfigMap must use e.g. configs/llama3_8b-8xb200-8k.toml
kubectl apply -f k8s/trainer/trainjob-single-llama3-8b-8xb200-8k.yaml

# Multi-node (2 pods, 8 GPUs each) — ConfigMap must use e.g. configs/llama3_70b-16xb200-8k.toml
kubectl apply -f k8s/trainer/trainjob-llama3-70b-16xb200-8k.yaml
```

## 4. Inspect and follow logs

```bash
kubectl get trainjobs -n llms-exp
kubectl get pods -n llms-exp
kubectl logs -n llms-exp <pod-name> -f
```

## Notes

- **Container name**: Must be `node` (required by the webhook in this cluster).
- **Toleration**: `nvidia.com/gpu: true` (NoSchedule) so pods schedule on GPU-tainted nodes.
- **ConfigMap**: User creates `torchtitan-job-config` in `llms-exp` with `config.toml` and `entrypoint.sh`; the runtime mounts it at `/config` and runs `/config/entrypoint.sh`.
