"""
Qwen-Inspired Transformer with Mixture of Experts

A from-scratch implementation of a Qwen-inspired transformer language model.
"""

from .model import Model
from .block import TransformerBlock
from .multi_head import MultiHeadAttention
from .moe import SparseMOE, MOERouter, Expert
from .rms import RMSLayer

__version__ = "0.1.0"
__all__ = [
    "Model",
    "TransformerBlock",
    "MultiHeadAttention",
    "SparseMOE",
    "MOERouter",
    "Expert",
    "RMSLayer",
]

