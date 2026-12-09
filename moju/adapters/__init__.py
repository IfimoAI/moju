"""Optional one-call audit adapters (Moju 2.6.0 §5)."""

from moju.adapters.torch_adapter import audit_torch_module
from moju.adapters.neuraloperator_adapter import audit_neuraloperator_model
from moju.adapters.physicsnemo_adapter import audit_physicsnemo_model

__all__ = [
    "audit_torch_module",
    "audit_neuraloperator_model",
    "audit_physicsnemo_model",
]
