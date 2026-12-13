# From Model to Production: Building Scalable and Reliable AI Systems with MLOps

### Production LLM Inference Infrastructure — From Model Serving to Observability

[![Workshop](https://img.shields.io/badge/Workshop-TSYP%2014-blue)](https://2026-tsyp.ieee.tn/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![vLLM](https://img.shields.io/badge/Inference-vLLM-green)](https://github.com/vllm-project/vllm)
[![Platform](https://img.shields.io/badge/Platform-Google%20Colab-orange)](https://colab.research.google.com/)

Welcome to the hands-on workshop **From Model to Production: Building Scalable and Reliable AI Systems with MLOps**, presented at **TSYP 14**.

This workshop explores how to move beyond running a pretrained model locally and build an observable, benchmarked, and scalable LLM inference infrastructure.

We will deploy an open-source language model using **vLLM**, expose inference APIs, investigate concurrent request handling, benchmark performance, implement routing, and monitor GPU and inference metrics using **Prometheus and Grafana**.

The implementation takes place in Google Colab, allowing participants to experiment with GPU-based inference without requiring a dedicated local GPU.

---

## Workshop Overview

A trained model is not automatically a production-ready service.

Production LLM applications require more than model weights. They need an inference engine, request scheduling, memory management, API interfaces, performance measurement, monitoring, and operational reliability.

Throughout this workshop, we will explore the infrastructure behind these components and implement a practical LLM inference pipeline.

### What we will build

- **Inference Engine:** Serve Qwen2.5-1.5B-Instruct using vLLM on a GPU.
- **API Layer:** Expose inference endpoints and build a FastAPI proxy.
- **Performance Benchmarking:** Evaluate latency, throughput, and concurrent request handling.
- **Load Balancing:** Explore request routing and worker health checks.
- **GPU Monitoring:** Collect GPU utilization, VRAM usage, and temperature.
- **Observability:** Integrate Prometheus and Grafana to visualize system performance.

## Learning Objectives

By the end of this workshop, participants should be able to:

1. Understand the architecture of production LLM inference systems.
2. Explain the difference between model weights and model serving infrastructure.
3. Deploy an instruction-tuned language model using vLLM.
4. Understand continuous batching and PagedAttention.
5. Interact with an OpenAI-compatible inference API.
6. Measure Time to First Token (TTFT), Time Per Output Token (TPOT), latency, and throughput.
7. Evaluate inference performance under concurrent workloads.
8. Build a basic FastAPI routing layer.
9. Collect GPU and inference metrics using exporters and Prometheus.
10. Visualize infrastructure metrics using Grafana.

---

## Architecture

The workshop follows this inference and observability architecture:

```text
                  CLIENT APPLICATIONS
                          |
                          v
                  FastAPI Gateway
                    (:8001 / :9001)
                          |
                          v
                  Load Balancer
                          |
              +-----------+-----------+
              |                       |
              v                       v
          vLLM Worker 1           vLLM Worker 2
             (:8000)                  (:8002)
              |                       |
              +-----------+-----------+
                          |
                          v
                    GPU Execution
                          |
              +-----------+-----------+
              |                       |
              v                       v
         vLLM Metrics             GPU Exporter
              |                       |
              +-----------+-----------+
                          |
                          v
                     Prometheus
                       (:9090)
                          |
                          v
                       Grafana
                       (:3000)
```

**Note:** This is the conceptual architecture. The Google Colab implementation is a prototype, and the number of independently running inference workers depends on the available infrastructure.

## Technology Stack

| Technology | Role |
|---|---|
| Python | Main implementation language |
| PyTorch | Deep learning and GPU execution |
| Qwen2.5-1.5B-Instruct | Pretrained instruction-following LLM |
| vLLM | High-throughput LLM inference engine |
| FastAPI | API gateway and routing |
| HTTPX / Requests | HTTP clients and benchmarking |
| Pandas | Benchmark data analysis |
| NVIDIA-SMI / NVML | GPU telemetry |
| Prometheus | Metrics collection and storage |
| Grafana | Monitoring dashboards |
| Google Colab | GPU execution environment |

## Workshop Implementation Roadmap

The practical implementation is organized into nine stages.

### Stage 01 — GPU and Environment Setup

- Connect to a Google Colab GPU runtime.
- Verify CUDA availability.
- Inspect GPU model, VRAM, and utilization.
- Install and verify vLLM.

### Stage 02 — Deploy Qwen2.5-1.5B-Instruct

- Load the pretrained model using vLLM.
- Launch the inference server.
- Expose the OpenAI-compatible API.
- Test `/v1/models` and `/v1/chat/completions`.

### Stage 03 — Explore vLLM Metrics

- Access the `/metrics` endpoint.
- Inspect available Prometheus metrics.
- Understand request, latency, and token-related measurements.
- Explore running and waiting requests.

### Stage 04 — GPU Telemetry

- Collect GPU utilization.
- Monitor VRAM consumption.
- Inspect GPU temperature and power usage.
- Understand how inference workloads affect GPU resources.

### Stage 05 — Benchmark Inference Performance

Evaluate the inference service under different workloads.

Key metrics:

| Metric | Description |
|---|---|
| TTFT | Time to First Token |
| TPOT | Time Per Output Token |
| End-to-End Latency | Total request completion time |
| Tokens/sec | Generated token throughput |
| Requests/sec | Request processing rate |
| P50 / P95 / P99 | Latency percentiles |

Run concurrent requests and analyze how increasing workload affects latency, throughput, and resource utilization.

### Stage 06 — FastAPI Routing

- Implement an API proxy.
- Separate client requests from the inference backend.
- Explore worker selection and request routing.
- Implement basic health checks and retry behavior.

### Stage 07 — Prometheus Configuration

- Configure Prometheus scrape targets.
- Collect vLLM metrics.
- Integrate custom GPU metrics.
- Inspect collected time-series data.

### Stage 08 — Custom GPU Exporter

- Implement a GPU metrics exporter.
- Expose GPU telemetry through an HTTP metrics endpoint.
- Make GPU metrics available to Prometheus.

### Stage 09 — Grafana Dashboards

- Connect Grafana to Prometheus.
- Visualize GPU utilization and VRAM usage.
- Monitor inference performance.
- Correlate benchmark activity with system resource consumption.

---

## Getting Started

### 1. Requirements

You will need:

- A Google account.
- Access to Google Colab.
- A GPU-enabled Colab runtime.
- Basic Python knowledge.
- Basic understanding of machine learning and neural networks.

No dedicated local GPU is required for the core workshop implementation.

### 2. Open the Notebook

Open the workshop notebook in the repository and select:

**Runtime → Change runtime type → GPU**

Verify that the GPU is available before proceeding.

### 3. Clone the Repository

You can clone the repository directly in Google Colab:

```bash
!git clone https://github.com/imenselmi/TSYP-14-workshop-From-Model-to-Production-Building-Scalable-and-Reliable-AI-Systems-with-MLOps.git

%cd TSYP-14-workshop-From-Model-to-Production-Building-Scalable-and-Reliable-AI-Systems-with-MLOps
```

### 4. Follow the Notebook

Execute the notebook cells in order.

The notebook guides you through environment setup, model deployment, API testing, benchmarking, GPU monitoring, and observability.

**Important:** Google Colab runtimes are ephemeral. If your session disconnects or restarts, background services such as vLLM may stop and need to be launched again.

---

## Important Concepts

### Continuous Batching

Traditional static batching groups requests together and often waits for a batch to finish before processing another.

Continuous batching dynamically schedules requests as generation progresses, allowing new requests to enter the execution process without waiting for all existing requests to finish.

### PagedAttention

PagedAttention manages the KV cache using non-contiguous memory blocks, improving memory management and enabling more efficient concurrent inference.

### TTFT — Time to First Token

Measures the time between submitting a request and receiving its first generated token.

It is particularly important for interactive applications.

### TPOT — Time Per Output Token

Measures the average time required to generate each subsequent output token.

It helps characterize streaming generation speed.

### Observability

Observability gives engineers visibility into the behavior and performance of an inference system.

In this workshop:

- vLLM exposes inference metrics.
- The GPU exporter exposes hardware metrics.
- Prometheus collects and stores metrics.
- Grafana visualizes the collected data.

---

## Colab Prototype vs. Production Infrastructure

This workshop demonstrates the core principles of production LLM inference using a lightweight, accessible environment.

However, Google Colab is not a substitute for a persistent production deployment.

| Workshop Environment | Production Environment |
|---|---|
| Ephemeral GPU runtime | Dedicated GPU infrastructure |
| Notebook-based execution | Containerized services |
| Local background processes | Orchestrated services |
| Demonstration routing | Production load balancing |
| Experimental benchmarks | Repeatable capacity testing |
| Temporary monitoring | Persistent observability |
| Manual setup | Automated CI/CD and infrastructure provisioning |

Production deployments may extend this architecture with Docker, Kubernetes, NVIDIA GPU Operator, Terraform, Helm, authentication, autoscaling, and reliability controls.

---

## Repository Structure

The repository contains the workshop notebook, implementation code, configuration, and supporting resources.

```text
.
├── notebooks/
│   └── workshop_notebook.ipynb
├── src/
│   └── inference_platform/
│       ├── inference/
│       ├── benchmarking/
│       ├── monitoring/
│       └── load_balancer/
├── configs/
├── monitoring/
├── tests/
├── results/
├── README.md
└── pyproject.toml
```

The exact contents may evolve as the workshop implementation is extended.

---

## Learning Resources

**Model**

- [Qwen2.5-1.5B-Instruct — Hugging Face](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

**Inference Engine**

- [vLLM Documentation](https://docs.vllm.ai/)
- [vLLM GitHub Repository](https://github.com/vllm-project/vllm)

**Frameworks and Monitoring**

- [PyTorch](https://pytorch.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Prometheus](https://prometheus.io/docs/introduction/overview/)
- [Grafana](https://grafana.com/docs/)

---

## Workshop Materials

- **Presentation:** [Production LLM Inference Infrastructure — Workshop Slides](https://docs.google.com/presentation/d/1h07zB5A3h5kAqGKdc-w63sfMfAKkMgUo/edit?usp=sharing)
- **Code and Notebook:** [GitHub Repository](https://github.com/imenselmi/TSYP-14-workshop-From-Model-to-Production-Building-Scalable-and-Reliable-AI-Systems-with-MLOps)

---

## About the Speaker

**Imen Selmi — AI & MLOps Engineer**

Working on Generative AI, LLMOps, AI infrastructure, and production LLM deployment.

- MLflow Ambassador
- Women Techmakers Ambassador

**Let's Connect**

- [LinkedIn](https://www.linkedin.com/)
- [GitHub](https://github.com/imenselmi)

---

## A Note to Participants

If you find this workshop and its resources useful, learn something new, or discover an idea worth exploring, please consider giving this repository a ⭐ on GitHub.

Feel free to fork the repository, experiment with the implementation, open issues, and share your feedback.

Your feedback and contributions help make these learning resources better for the community.

**Thank you for participating, and happy building!**

---

*This workshop is an educational implementation designed to introduce the architecture and engineering principles behind production LLM inference systems.*
