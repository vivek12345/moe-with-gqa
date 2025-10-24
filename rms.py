"""
RMS (Root Mean Square) Layer Normalization

This module implements RMS Layer Normalization, which is an alternative to standard
LayerNorm that normalizes based on the root mean square of the inputs. It's more
efficient as it doesn't require computing the mean and variance separately.
"""

import torch
import torch.nn as nn

class RMSLayer(nn.Module):
	"""
	Root Mean Square Layer Normalization.
	
	Instead of normalizing using mean and variance like standard LayerNorm,
	RMS normalization scales by the root mean square of the activations.
	This is computationally more efficient and is used in models like LLaMA and Qwen.
	
	Args:
		emb_dim (int): Embedding dimension to normalize
		eps (float): Small epsilon value to prevent division by zero (default: 0.0001)
	"""
	def __init__(self, emb_dim, eps=0.0001):
		super().__init__()
		# Learnable scaling parameter (gamma)
		self.scale = nn.Parameter(torch.ones(emb_dim))
		self.eps = eps

	def forward(self, x):
		"""
		Apply RMS normalization to the input tensor.
		
		Args:
			x (torch.Tensor): Input tensor of shape (batch_size, seq_len, emb_dim)
			
		Returns:
			torch.Tensor: RMS normalized tensor scaled by learnable parameter
		"""
		# Compute root mean square: sqrt(mean(x^2) + eps)
		rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)

		# Normalize by RMS
		normalized_x = x / rms

		# Apply learnable scaling
		return self.scale * normalized_x