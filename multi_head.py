"""
Multi-Head Attention Module

This module implements the multi-head self-attention mechanism, a core component
of transformer architectures. It allows the model to jointly attend to information
from different representation subspaces at different positions.
"""

import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
	"""
	Multi-Head Self-Attention mechanism with causal masking.
	
	The attention mechanism allows each position in the sequence to attend to all
	positions up to and including itself (causal/autoregressive attention). The
	multi-head design allows the model to attend to different aspects of the input
	in parallel.
	
	Args:
		emb_dim (int): Embedding dimension
		num_heads (int): Number of attention heads
		context_length (int): Maximum sequence length
		dropout (float): Dropout probability
		qkv_bias (bool): Whether to include bias in query, key, value projections
	"""
	def __init__(self, emb_dim, num_heads, context_length, dropout, qkv_bias=False):
		super().__init__()

		assert emb_dim % num_heads == 0, "Emb dim should be equally divisible between num of heads"
		self.num_heads = num_heads
		self.head_dim = emb_dim // num_heads  # Fixed: use integer division

		# Linear projections for queries, keys, and values
		self.W_Query = nn.Linear(emb_dim, emb_dim, bias=qkv_bias)
		self.W_Key = nn.Linear(emb_dim, emb_dim, bias=qkv_bias)
		self.W_Value = nn.Linear(emb_dim, emb_dim, bias=qkv_bias)

		self.dropout = nn.Dropout(dropout)

		# Output projection
		self.out_project = nn.Linear(emb_dim, emb_dim, bias=qkv_bias)

		# Register causal mask as a buffer (not a parameter)
		# Upper triangular matrix with 1s above diagonal -> prevents attending to future tokens
		self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

	def forward(self, x):
		"""
		Apply multi-head self-attention.
		
		Args:
			x (torch.Tensor): Input tensor of shape (batch_size, context_length, emb_dim)
			
		Returns:
			torch.Tensor: Output tensor of shape (batch_size, context_length, emb_dim)
		"""
		batch_size, context_length, emb_dim = x.shape

		# Project inputs to queries, keys, and values
		queries = self.W_Query(x)  # (batch_size, context_length, emb_dim)
		keys = self.W_Key(x)       # (batch_size, context_length, emb_dim)
		values = self.W_Value(x)   # (batch_size, context_length, emb_dim)

		# Reshape for multi-head attention: split emb_dim into num_heads * head_dim
		queries = queries.view(batch_size, context_length, self.num_heads, self.head_dim)
		keys = keys.view(batch_size, context_length, self.num_heads, self.head_dim)
		values = values.view(batch_size, context_length, self.num_heads, self.head_dim)

		# Transpose to get (batch_size, num_heads, context_length, head_dim)
		# This allows parallel processing of different heads
		queries = queries.transpose(1, 2)
		keys = keys.transpose(1, 2)
		values = values.transpose(1, 2)

		# Compute attention scores: Q @ K^T / sqrt(head_dim)
		attention_scores = queries @ keys.transpose(2, 3)
		
		# Apply causal mask: prevent attending to future positions
		attention_scores.masked_fill_(
			self.mask.bool()[:context_length, :context_length], 
			-torch.inf
		)

		# Apply softmax to get attention weights
		attention_weights = torch.softmax(attention_scores / (self.head_dim ** 0.5), dim=-1)
		attention_weights = self.dropout(attention_weights)

		# Apply attention weights to values
		context_vectors = attention_weights @ values
		
		# Transpose back and reshape: (batch_size, context_length, emb_dim)
		context_vectors = context_vectors.transpose(1, 2)
		context_vectors = context_vectors.contiguous().view(batch_size, context_length, emb_dim)

		# Final output projection
		return self.out_project(context_vectors)



