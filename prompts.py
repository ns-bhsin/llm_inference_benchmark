SHORT_PROMPTS = [
    "What is 2+2?",
    "Name three colors.",
    "Say hello in Japanese.",
]

MEDIUM_PROMPTS = [
    "Explain the difference between TCP and UDP in networking. "
    "Cover reliability, ordering, speed, and typical use cases for each protocol.",

    "Describe how a neural network learns through backpropagation. "
    "Include the role of loss functions, gradients, and weight updates.",

    "Compare and contrast SQL and NoSQL databases. "
    "Discuss data models, scalability, consistency guarantees, and when to use each.",
]

LONG_PROMPTS = [
    "Write a comprehensive guide to building a production-ready Kubernetes cluster. "
    "Cover the following topics in detail: control plane components (API server, etcd, "
    "scheduler, controller manager), worker node setup, networking (CNI plugins, "
    "service mesh), storage (PersistentVolumes, StorageClasses, CSI drivers), "
    "security (RBAC, network policies, pod security standards), monitoring "
    "(Prometheus, Grafana, alerting), and CI/CD integration. For each topic, "
    "explain the concepts, provide configuration examples, and discuss best practices. "
    "Also cover common pitfalls and debugging strategies.",

    "Write a detailed technical analysis of GPU memory management for large language model "
    "inference. Cover the following: GPU memory hierarchy (registers, shared memory, L1/L2 "
    "cache, global memory), how transformer models consume memory (weights, KV cache, "
    "activations), memory optimization techniques (quantization, paged attention, tensor "
    "parallelism, pipeline parallelism), and the tradeoffs between throughput and latency. "
    "Include concrete calculations for a 20B parameter model with 128K context length on "
    "an A100 80GB GPU. Discuss how vLLM, TensorRT-LLM, and other frameworks handle "
    "memory management differently.",

    "Design a complete distributed system architecture for a real-time recommendation "
    "engine that serves 10 million users with sub-100ms latency. Cover data ingestion "
    "(event streaming with Kafka), feature engineering (real-time and batch features), "
    "model serving (online inference with GPU acceleration), caching strategies "
    "(multi-tier caching with Redis and CDN), A/B testing framework, monitoring and "
    "observability, and graceful degradation. For each component, discuss technology "
    "choices, scalability considerations, and failure modes. Include a capacity "
    "planning section with concrete numbers.",
]

PROMPT_SETS = {
    "short": SHORT_PROMPTS,
    "medium": MEDIUM_PROMPTS,
    "long": LONG_PROMPTS,
}
