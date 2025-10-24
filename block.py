"""
Transformer Block Module

This module implements a complete transformer block with multi-head attention,
RMS normalization, and sparse mixture of experts. It follows the pre-normalization
architecture similar to models like Qwen and LLaMA.
"""

import torch
import torch.nn as nn
from .rms import RMSLayer
from .multi_head import MultiHeadAttention
from .moe import SparseMOE

class TransformerBlock(nn.Module):
	"""
	A single transformer block with attention and MoE feed-forward layer.
	
	Architecture follows pre-norm design:
	1. RMSNorm -> Multi-Head Attention -> Residual Connection
	2. RMSNorm -> Sparse MoE -> Residual Connection
	
	This is similar to the architecture used in modern LLMs like Qwen and LLaMA.
	
	Args:
		config (dict): Configuration dictionary containing:
			- emb_dim: Embedding dimension
			- num_heads: Number of attention heads
			- context_length: Maximum sequence length
			- dropout: Dropout probability
			- qkv_bias: Whether to use bias in attention projections
		num_experts (int): Number of expert networks in MoE layer
		top_k (int): Number of experts to route each token to
		use_noisy_top_k (bool): Whether to add noise to routing
	"""
	def __init__(self, config, num_experts, top_k, use_noisy_top_k):
		super().__init__()  # Fixed: Added missing super().__init__()
		
		# First RMS normalization (before attention)
		self.rms_1 = RMSLayer(config["emb_dim"])

		# Multi-head self-attention
		self.attn = MultiHeadAttention(
			emb_dim=config["emb_dim"],
			num_heads=config["num_heads"],
			context_length=config["context_length"],
			dropout=config["dropout"],
			qkv_bias=config["qkv_bias"]
		)

		# Second RMS normalization (before MoE)
		self.rms_2 = RMSLayer(config["emb_dim"])

		# Sparse Mixture of Experts feed-forward layer
		self.moe = SparseMOE(config, num_experts, top_k, use_noisy_top_k)

	def forward(self, x):
		"""
		Forward pass through the transformer block.
		
		Applies pre-normalization architecture:
		- Normalize -> Attention -> Add residual
		- Normalize -> MoE -> Add residual
		
		Args:
			x (torch.Tensor): Input tensor of shape (batch_size, context_length, emb_dim)
			
		Returns:
			torch.Tensor: Output tensor of same shape as input
		"""
		batch_size, context_length, emb_dim = x.shape

		# First sub-layer: Attention with residual connection
		shortcut = x
		x = self.rms_1(x)           # Pre-normalization
		x = self.attn(x)            # Multi-head attention
		x = x + shortcut            # Residual connection

		# Second sub-layer: MoE with residual connection
		shortcut = x
		x = self.rms_2(x)           # Pre-normalization
		x = self.moe(x)             # Sparse MoE
		x = x + shortcut            # Residual connection

		return x