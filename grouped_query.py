import torch
import torch.nn as nn

class GroupedQueryAttention(nn.Module):
	"""
	Grouped Query Attention (GQA) mechanism.
	
	GQA is a memory-efficient variant of multi-head attention where multiple query heads
	share the same key-value heads. This reduces the number of KV parameters and KV cache
	size during inference while maintaining most of the performance benefits of full MHA.
	
	Example: With 8 query heads and 2 KV heads, queries are split into 4 groups,
	where each group of 2 query heads shares 1 KV head pair.
	"""
	def __init__(self, emb_dim, num_heads, num_kv_heads, context_length, dropout, qkv_bias=False):
		"""
		Initialize Grouped Query Attention layer.
		
		Args:
			emb_dim: Embedding dimension (model hidden size)
			num_heads: Number of query heads
			num_kv_heads: Number of key-value heads (must divide num_heads evenly)
			context_length: Maximum sequence length for causal masking
			dropout: Dropout probability for attention weights
			qkv_bias: Whether to use bias in QKV projection layers
		"""
		super().__init__()
		# Ensure embedding dimension can be evenly split across all heads
		assert emb_dim % num_heads == 0, "Emb dim should be equally divisible between num of heads"
		# Ensure query heads can be evenly grouped to share KV heads
		assert num_heads % num_kv_heads == 0, "Num heads should be divisible by shared kv heads"

		self.num_heads = num_heads  # Total number of query heads
		self.num_kv_heads = num_kv_heads  # Number of shared KV heads
		self.head_dim = emb_dim // num_heads  # Dimension per attention head
		self.groups = self.num_heads // self.num_kv_heads  # Number of query heads per KV head

		# Query projection: full dimension (one head per query head)
		self.W_Query = nn.Linear(emb_dim, emb_dim, bias=qkv_bias)
		# Key projection: reduced dimension (fewer KV heads than query heads)
		self.W_Key = nn.Linear(emb_dim, self.head_dim*num_kv_heads, bias=qkv_bias)
		# Value projection: reduced dimension (matches key dimension)
		self.W_Value = nn.Linear(emb_dim, self.head_dim*num_kv_heads, bias=qkv_bias)

		self.dropout = nn.Dropout(dropout)
		# Create causal mask: upper triangular matrix to prevent attending to future tokens
		self.register_mask("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))
		# Output projection to combine attention outputs back to embedding dimension
		self.out_project = nn.Linear(emb_dim, emb_dim, bias=qkv_bias)

	def forward(self, x):
		"""
		Forward pass for Grouped Query Attention.
		
		Args:
			x: Input tensor of shape (batch_size, context_length, emb_dim)
		
		Returns:
			Output tensor of shape (batch_size, context_length, emb_dim)
		"""
		batch_size, context_length, emb_dim = x.shape
		
		# Step 1: Project input to queries, keys, and values
		queries = self.W_Query(x)  # (batch, seq_len, emb_dim)
		keys = self.W_Key(x)  # (batch, seq_len, head_dim * num_kv_heads)
		values = self.W_Value(x)  # (batch, seq_len, head_dim * num_kv_heads)

		# Step 2: Reshape to separate attention heads
		# Queries: split into num_heads separate heads
		queries = queries.view(batch_size, context_length, self.num_heads, self.head_dim)
		# Keys/Values: split into num_kv_heads (fewer than query heads)
		keys = keys.view(batch_size, context_length, self.num_kv_heads, self.head_dim)
		values = values.view(batch_size, context_length, self.num_kv_heads, self.head_dim)

		# Step 3: Transpose to bring head dimension first: (batch, heads, seq_len, head_dim)
		# This format is more efficient for batch matrix multiplication
		queries = queries.transpose(1,2)
		keys = keys.transpose(1,2)
		values = values.transpose(1,2)

		# Step 4: Expand KV heads to match number of query heads
		# If groups > 1, each KV head is shared across multiple query heads
		# repeat_interleave duplicates each KV head 'groups' times
		if self.groups > 1:
			keys = keys.repeat_interleave(self.groups, dim=1)
			values = values.repeat_interleave(self.groups, dim=1)

		# Step 5: Compute attention scores: Q @ K^T / sqrt(head_dim)
		# Shape: (batch, num_heads, seq_len, seq_len)
		attention_scores = queries @ keys.transpose(2,3)
		# Apply causal mask: prevent attending to future positions
		attention_scores.masked_fill_(self.mask.bool()[:context_length, :context_length], -torch.inf)

		# Step 6: Convert scores to probabilities via softmax
		attention_weights = torch.softmax(attention_scores, dim=-1)

		# Step 7: Apply dropout for regularization
		attention_weights = self.dropout(attention_weights)

		# Step 8: Compute weighted sum of values using attention weights
		# Shape: (batch, num_heads, seq_len, head_dim)
		context_vectors = attention_weights @ values
		# Transpose back to: (batch, seq_len, num_heads, head_dim)
		context_vectors = context_vectors.transpose(1,2)

		# Step 9: Concatenate all heads back together
		# contiguous() ensures memory layout is compatible with view()
		context_vectors = context_vectors.contiguous().view(batch_size, context_length, emb_dim)

		# Step 10: Apply final output projection
		return self.out_project(context_vectors)





