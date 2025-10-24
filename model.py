"""
Qwen-inspired Transformer Model

This module implements a complete transformer language model inspired by Qwen,
featuring RMS normalization, multi-head attention, and sparse mixture of experts.
"""

import torch
import torch.nn as nn
from .block import TransformerBlock
from .rms import RMSLayer

class Model(nn.Module):
	"""
	Transformer Language Model with Sparse Mixture of Experts.
	
	This model implements a decoder-only transformer architecture similar to Qwen,
	with the following key features:
	- Token and positional embeddings
	- Multiple transformer blocks with attention and MoE
	- RMS Layer Normalization
	- Final linear projection to vocabulary
	
	Args:
		config (dict): Model configuration containing:
			- vocab_size: Size of the vocabulary
			- emb_dim: Embedding dimension
			- context_length: Maximum sequence length
			- num_layers: Number of transformer blocks
			- num_heads: Number of attention heads
			- dropout: Dropout probability
			- qkv_bias: Whether to use bias in attention projections
		num_experts (int): Number of expert networks in each MoE layer
		top_k (int): Number of experts to activate per token
		use_noisy_top_k (bool): Whether to add noise to expert routing
	"""
	def __init__(self, config, num_experts, top_k, use_noisy_top_k):
		super().__init__()  # Fixed: Added missing super().__init__()
		
		# Token embeddings: map token IDs to dense vectors
		self.tok_emb = nn.Embedding(config["vocab_size"], config["emb_dim"])
		
		# Positional embeddings: add position information to tokens
		self.pos_emb = nn.Embedding(config["context_length"], config["emb_dim"])

		# Stack of transformer blocks
		self.transformer_blocks = nn.Sequential(*[
			TransformerBlock(config, num_experts, top_k, use_noisy_top_k)
			for _ in range(config["num_layers"])
		])

		# Final normalization layer before output projection
		self.final_layer_norm = RMSLayer(config["emb_dim"])
		
		# Output projection: map embeddings to vocabulary logits
		self.output = nn.Linear(config["emb_dim"], config["vocab_size"])

	def forward(self, idx):
		"""
		Forward pass through the model.
		
		Args:
			idx (torch.Tensor): Input token IDs of shape (batch_size, context_length)
			
		Returns:
			torch.Tensor: Logits over vocabulary of shape (batch_size, context_length, vocab_size)
		"""
		batch_size, context_length = idx.shape

		# Generate token embeddings
		token_emb = self.tok_emb(idx)
		
		# Generate positional embeddings
		# Note: positions are always 0 to context_length-1
		pos_emb = self.pos_emb(torch.arange(context_length, device=idx.device))

		# Combine token and position embeddings
		x = token_emb + pos_emb

		# Pass through transformer blocks
		x = self.transformer_blocks(x)

		# Apply final normalization
		x = self.final_layer_norm(x)

		# Project to vocabulary space
		logits = self.output(x)

		return logits
