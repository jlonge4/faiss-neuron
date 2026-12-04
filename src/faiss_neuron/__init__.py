"""faiss-neuron: a minimal FAISS-compatible vector search port for AWS Trainium (NKI)."""

from .index import (
    METRIC_INNER_PRODUCT,
    METRIC_L2,
    IndexFlat,
    IndexFlatIP,
    IndexFlatL2,
    index_cpu_to_neuron,
    index_neuron_to_cpu,
)

__version__ = "0.1.0"

__all__ = [
    "METRIC_INNER_PRODUCT",
    "METRIC_L2",
    "IndexFlat",
    "IndexFlatIP",
    "IndexFlatL2",
    "index_cpu_to_neuron",
    "index_neuron_to_cpu",
]
