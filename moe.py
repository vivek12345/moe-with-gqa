"""
Sparse Mixture of Experts (MoE) Module

This module implements a Sparse Mixture of Experts layer, which routes each token
to a subset of expert networks. This allows the model to scale capacity without
proportionally increasing computation.
"""

import torch 
import torch.nn as nn
from torch.nn import functional as F

class MOERouter(nn.Module):
	"""
	Router for Mixture of Experts that determines which experts to use for each token.
	
	The router computes a score for each expert and selects the top-k experts for each
	token. It uses sparse routing to ensure only a subset of experts are activated.
	
	Args:
		config (dict): Model configuration containing 'emb_dim'
		num_experts (int): Total number of expert networks
		top_k (int): Number of experts to route each token to (default: 2)
		use_noisy_top_k (bool): Whether to add noise to routing for exploration (default: False)
	"""
	def __init__(self, config, num_experts, top_k=2, use_noisy_top_k=False):
		super().__init__()
		# Linear layer to compute routing scores for each expert
		self.router_weights = nn.Linear(config["emb_dim"], num_experts, bias=False)
		self.top_k = top_k
		self.use_noisy_top_k = use_noisy_top_k
		# Optional noise weights for exploration during training
		self.noise_weights = nn.Linear(config["emb_dim"], num_experts, bias=False) if self.use_noisy_top_k else None

	def forward(self, x):
		"""
		Route tokens to top-k experts based on learned routing weights.
		
		Args:
			x (torch.Tensor): Input tensor of shape (batch_size, context_length, emb_dim)
			
		Returns:
			tuple: (router_logits, top_k_positions)
				- router_logits: Softmax probabilities for selected experts (batch_size, context_length, num_experts)
				- top_k_positions: Indices of selected top-k experts (batch_size, context_length, top_k)
		
		Example walkthrough with batch_size=1, context_length=4, emb_dim=8, num_experts=3, top_k=2:
		
		Input x shape: (1, 4, 8)
		  - 1 batch
		  - 4 tokens: ["The", "weather", "is", "bad"]
		  - 8-dimensional embeddings
		
		"""
		batch_size, context_length, emb_dim = x.shape

		# Compute routing logits for each expert
		logits = self.router_weights(x)  # Shape: (batch_size, context_length, num_experts)
		"""
		Step 1: Compute routing logits
		  logits = self.router_weights(x)  # Shape: (1, 4, 3)
		  Example values:
		           Expert 0    Expert 1    Expert 2
		    The      0.3421      0.8934     -0.2341
		    weather  -0.1234     0.5621      0.7834
		    is       0.4532     -0.3421      0.6543
		    bad      0.2134      0.4532     -0.1234
		"""
		# Add noise for exploration during training (optional)
		if self.use_noisy_top_k:
			# Generate noise using softplus activation and random sampling
			noise = F.softplus(self.noise_weights(x))
			noise *= torch.randn_like(noise)
			logits += noise

		# Select top-k experts for each token
		top_k_logits, top_k_positions = logits.topk(self.top_k, dim=-1)
		"""
		Step 2: Select top-k experts for each token
		  top_k_logits shape: (1, 4, 2) - the 2 highest scores per token
		  top_k_positions shape: (1, 4, 2) - indices of those experts
		  Example:
		    The     -> Experts [1, 0] (scores: [0.8934, 0.3421])
		    weather -> Experts [2, 1] (scores: [0.7834, 0.5621])
		    is      -> Experts [2, 0] (scores: [0.6543, 0.4532])
		    bad     -> Experts [1, 0] (scores: [0.4532, 0.2134])
			┌──────────────────┐
			│        The       │
			├──────────────────┤
			│  █████           │
			│  █████           │
			│  █████           │
			│  █████           │
			│  █████           │
			│  █████  █████    │
			│  █████  █████    │
			│  █████  █████    │
			│  ──────────────  │
			│  Exp1   Exp0     │
			│  0.8934  0.3421  │
			└──────────────────┘
		"""

		# Create sparse logits: set non-top-k values to -inf
		zeroes = torch.full_like(logits, float('-inf'))
		
		sparse_logits = zeroes.scatter_(-1, top_k_positions, top_k_logits)
		"""
		Step 3: Create sparse logits (set non-selected experts to -inf)
		  sparse_logits shape: (1, 4, 3)
		  Example for token "The":
		    The: [0.3421, 0.8934, -inf] - only experts 0 and 1 have real values
			weather: [-inf, 0.5621, 0.7834]
			is: [0.4532, -inf, 0.6543]
			bad: [0.2134, 0.4532, -inf]
		"""

		# Apply softmax to get routing probabilities (only top-k will have non-zero values)
		router_logits = torch.softmax(sparse_logits, dim=-1)
		"""
		Step 4: Apply softmax to get routing probabilities (only top-k will have non-zero values)
		  router_logits shape: (1, 4, 3)
		  Example (probabilities sum to 1.0 per token):
		           Expert 0    Expert 1    Expert 2
		    The      0.3654      0.6346      0.0000
		    weather  0.0000      0.4456      0.5544
		    is       0.4123      0.0000      0.5877
		    bad      0.4389      0.5611      0.0000
		"""

		return router_logits, top_k_positions

class Expert(nn.Module):
	"""
	Individual expert network in the Mixture of Experts.
	
	Each expert is a simple feed-forward network with expansion and contraction.
	The expansion factor of 4x is standard in transformer architectures.
	
	Args:
		emb_dim (int): Embedding dimension
		dropout (float): Dropout probability for regularization
	"""
	def __init__(self, emb_dim, dropout):
		super().__init__()
		self.layers = nn.Sequential(
			nn.Linear(emb_dim, 4*emb_dim),  # Expand to 4x dimension
			nn.GELU(),                       # GELU activation (smoother than ReLU)
			nn.Linear(4*emb_dim, emb_dim),  # Contract back to original dimension
			nn.Dropout(dropout)              # Dropout for regularization
		)

	def forward(self, x):
		"""
		Apply expert transformation to input.
		
		Args:
			x (torch.Tensor): Input tensor
			
		Returns:
			torch.Tensor: Transformed output with same shape as input
		"""
		return self.layers(x)


class SparseMOE(nn.Module):
	"""
	Sparse Mixture of Experts Layer.
	
	This layer implements sparse routing where each token is processed by only a subset
	(top-k) of the available experts. The outputs are weighted by the router's learned
	probabilities and combined.
	
	This design allows for larger model capacity without proportionally increasing
	computational cost, as only top-k experts are activated per token.
	
	Args:
		config (dict): Model configuration containing 'emb_dim' and 'dropout'
		num_experts (int): Total number of expert networks
		top_k (int): Number of experts to route each token to
		use_noisy_top_k (bool): Whether to use noisy routing for exploration
	"""
	def __init__(self, config, num_experts, top_k, use_noisy_top_k):
		super().__init__()
		self.router = MOERouter(config, num_experts, top_k, use_noisy_top_k)
		self.experts = nn.ModuleList(
			[Expert(config["emb_dim"], config["dropout"]) for _ in range(num_experts)]
		)
		self.top_k = top_k
		self.num_experts = num_experts

	def forward(self, x):
		"""
		Route tokens to experts and combine their outputs.
		
		For each token, the router determines which top-k experts to use. Only those
		experts process the token, and their outputs are weighted by the routing
		probabilities before being summed.
		
		Args:
			x (torch.Tensor): Input tensor of shape (batch_size, context_length, emb_dim)
			
		Returns:
			torch.Tensor: Combined expert outputs (batch_size, context_length, emb_dim)
		"""
		batch_size, context_length, emb_dim = x.shape

		# Get routing probabilities and top-k expert indices
		router_output, top_k_positions = self.router(x)
		"""
		router_logits shape: (1, 4, 3)
		  Example (probabilities sum to 1.0 per token):
		           Expert 0    Expert 1    Expert 2
		    The      0.3654      0.6346      0.0000
		    weather  0.0000      0.4456      0.5544
		    is       0.4123      0.0000      0.5877
		    bad      0.4389      0.5611      0.0000
		top_k_positions shape: (1, 4, 2)
		  Example:
		    The     -> Experts [1, 0] (scores: [0.8934, 0.3421])
		    weather -> Experts [2, 1] (scores: [0.7834, 0.5621])
		    is      -> Experts [2, 0] (scores: [0.6543, 0.4532])
		    bad     -> Experts [1, 0] (scores: [0.4532, 0.2134])
		"""

		# Initialize output tensor
		final_output = torch.zeros_like(x)
		"""
		Initialize final output tensor with zeros
		final_output shape: (1, 4, 8)
		  Example (before expert processing):
		           dim0  dim1  dim2  dim3  dim4  dim5  dim6  dim7
		    The    0.0   0.0   0.0   0.0   0.0   0.0   0.0   0.0
		    weather 0.0   0.0   0.0   0.0   0.0   0.0   0.0   0.0  
		    is     0.0   0.0   0.0   0.0   0.0   0.0   0.0   0.0
		    bad    0.0   0.0   0.0   0.0   0.0   0.0   0.0   0.0
		"""

		# Flatten batch and sequence dimensions for efficient processing
		router_output_flat = router_output.view(batch_size*context_length, self.num_experts)
		"""
		router_output_flat shape: (4, 3)
		  Example:
		    [0.3654, 0.6346, 0.0000]
		    [0.0000, 0.4456, 0.5544]
		    [0.4123, 0.0000, 0.5877]
		    [0.4389, 0.5611, 0.0000]
		"""
		x_flat = x.view(batch_size*context_length, emb_dim)
		"""
		x_flat shape: (4, 8)
		  Example:
		  Example (flattened input embeddings):
		    The     [0.2341, -0.1234,  0.8765,  0.3421, -0.5678,  0.1234, -0.4321,  0.7654]
		    weather [-0.3421,  0.5678, -0.1234,  0.7654,  0.2341, -0.8765,  0.3421, -0.1234]
		    is      [0.7654, -0.2341,  0.5678, -0.3421,  0.1234,  0.4321, -0.7654,  0.2341]
		    bad     [-0.1234,  0.7654, -0.4321,  0.2341, -0.5678,  0.3421, -0.1234,  0.8765]
		"""


		# Process each expert
		for i, expert in enumerate(self.experts):
			# Create mask for tokens assigned to this expert
			expert_mask = (top_k_positions == i).any(dim=-1)
			"""
			expert_mask shape: (1, 4)
			  Example:
			    Expert 0: [True, False, True, True]  # Tokens "The" and "is" and "bad" use Expert 0
			"""
			flat_mask = expert_mask.view(-1)
			"""
			flat_mask shape: (4,)
			  Example:
			    [True, False, True, True]
			"""

			# Only process if this expert has assigned tokens
			if flat_mask.any():
				# Get inputs for this expert
				expert_input = x_flat[flat_mask]
				"""
				expert_input shape: (3, 8)
				  Example:
				    Expert 0: [0.2341, -0.1234,  0.8765,  0.3421, -0.5678,  0.1234, -0.4321,  0.7654] => Token "The"
				    Expert 0: [0.7654, -0.2341,  0.5678, -0.3421,  0.1234,  0.4321, -0.7654,  0.2341] => Token "is"
				    Expert 0: [-0.1234,  0.7654, -0.4321,  0.2341, -0.5678,  0.3421, -0.1234,  0.8765] => Token "bad"
				"""
				# Process through expert network
				expert_output = expert(expert_input)
				"""
				expert_output shape: (3, 8)
				  Example:
				    Expert 0: [0.2341, -0.1234,  0.8765,  0.3421, -0.5678,  0.1234, -0.4321,  0.7654] => Token "The"
				    Expert 0: [-0.3421,  0.5678, -0.1234,  0.7654,  0.2341, -0.8765,  0.3421, -0.1234] => Token "is"
				    Expert 0: [0.7654, -0.2341,  0.5678, -0.3421,  0.1234,  0.4321, -0.7654,  0.2341] => Token "bad"
				"""

				# Get routing weights for this expert
				gated_scores = router_output_flat[flat_mask, i].unsqueeze(1)
				"""
				gated_scores shape: (3, 1)
				  Example:
				    Expert 0: [0.3654] 
				    Expert 0: [0.4456]
				    Expert 0: [0.5544]
				"""

				# Weight expert output by routing probability
				weighted_output = expert_output * gated_scores
				"""
				weighted_output shape: (3, 8)
				  Example:
				    Expert 0: [0.2341, -0.1234,  0.8765,  0.3421, -0.5678,  0.1234, -0.4321,  0.7654] => Token "The"
				    Expert 0: [-0.3421,  0.5678, -0.1234,  0.7654,  0.2341, -0.8765,  0.3421, -0.1234] => Token "is"
				    Expert 0: [0.7654, -0.2341,  0.5678, -0.3421,  0.1234,  0.4321, -0.7654,  0.2341] => Token "bad"
				"""

				final_output[expert_mask] += weighted_output.squeeze(1)
				"""
				final_output shape: (1, 4, 8)
				  Example:
				    The     [0.2341, -0.1234,  0.8765,  0.3421, -0.5678,  0.1234, -0.4321,  0.7654] => Token "The"
				    weather [0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000]
				    is      [0.7654, -0.2341,  0.5678, -0.3421,  0.1234,  0.4321, -0.7654,  0.2341]
				    bad     [-0.1234,  0.7654, -0.4321,  0.2341, -0.5678,  0.3421, -0.1234,  0.8765]
				"""

		return final_output

def main():
	"""
	Example demonstrating the Sparse MoE layer with detailed tensor walkthrough.
	
	This example creates a simple vocabulary, generates embeddings, and shows
	how tokens are routed through different experts in the MoE layer.
	
	Configuration:
	- Batch size: 1
	- Context length: 4 (4 tokens)
	- Embedding dimension: 8
	- Number of experts: 3
	- Top-k: 2 (each token routed to 2 experts)
	"""
	torch.manual_seed(123)
	
	# Example input sentence
	input_text = "The weather is bad"

	# Simple tokenization for demonstration
	token_ids = [0, 1, 2, 3]
	vocab = {
		0: "The",
		1: "weather",
		2: "is",
		3: "bad"
	}

	# Model configuration
	config = {
		"vocab_size": 4,
		"context_length": 4,
		"emb_dim": 8,
		"dropout": 0.0  # Set to 0 for reproducible example
	}

	num_experts = 3
	top_k = 2

	print("="*70)
	print("SPARSE MIXTURE OF EXPERTS - DETAILED WALKTHROUGH")
	print("="*70)
	print(f"\nConfiguration:")
	print(f"  - Input text: '{input_text}'")
	print(f"  - Batch size: 1")
	print(f"  - Context length (tokens): 4")
	print(f"  - Embedding dimension: 8")
	print(f"  - Number of experts: {num_experts}")
	print(f"  - Top-k (experts per token): {top_k}")
	
	# Create MoE layer with 3 experts, routing each token to top 2 experts
	layer = SparseMOE(config, num_experts=num_experts, top_k=top_k, use_noisy_top_k=False)

	# Create embedding layers
	tok_emb_layer = nn.Embedding(config["vocab_size"], config["emb_dim"])
	pos_emb_layer = nn.Embedding(config["context_length"], config["emb_dim"])

	# Generate token and position embeddings
	token_emb = tok_emb_layer(torch.tensor(token_ids))
	pos_emb = pos_emb_layer(torch.arange(config["context_length"]))

	# Combine embeddings
	input_emb = token_emb + pos_emb

	# Add batch dimension: shape becomes (1, 4, 8)
	batch = input_emb.unsqueeze(0)

	print(f"\n" + "-"*70)
	print("STEP 1: INPUT TENSOR")
	print("-"*70)
	print(f"Shape: {batch.shape} -> (batch_size=1, context_length=4, emb_dim=8)")
	print(f"\nInput tensor (first 2 tokens shown):")
	print(f"Token 0 ('The'):     {batch[0, 0, :].detach().numpy()}")
	print(f"Token 1 ('weather'): {batch[0, 1, :].detach().numpy()}")
	
	# Manually walk through the routing process
	print(f"\n" + "-"*70)
	print("STEP 2: ROUTING - Computing Expert Scores")
	print("-"*70)
	
	with torch.no_grad():
		# Get router logits
		logits = layer.router.router_weights(batch)
		print(f"Router logits shape: {logits.shape} -> (batch=1, tokens=4, experts=3)")
		print(f"\nRouter logits (scores for each token-expert pair):")
		print(f"         Expert 0    Expert 1    Expert 2")
		for i, token in enumerate(vocab.values()):
			print(f"{token:8s} {logits[0, i, 0]:9.4f}   {logits[0, i, 1]:9.4f}   {logits[0, i, 2]:9.4f}")
		
		# Get top-k
		top_k_logits, top_k_positions = logits.topk(top_k, dim=-1)
		
		print(f"\n" + "-"*70)
		print("STEP 3: TOP-K SELECTION")
		print("-"*70)
		print(f"Top-{top_k} expert indices for each token:")
		for i, token in enumerate(vocab.values()):
			experts = top_k_positions[0, i, :].tolist()
			scores = top_k_logits[0, i, :].tolist()
			print(f"{token:8s} -> Experts {experts} (scores: [{scores[0]:.4f}, {scores[1]:.4f}])")
		
		# Create sparse logits
		zeroes = torch.full_like(logits, float('-inf'))
		sparse_logits = zeroes.scatter_(-1, top_k_positions, top_k_logits)
		router_probs = torch.softmax(sparse_logits, dim=-1)
		
		print(f"\n" + "-"*70)
		print("STEP 4: ROUTING PROBABILITIES (after softmax)")
		print("-"*70)
		print(f"Normalized weights (sum to 1.0 for each token):")
		print(f"         Expert 0    Expert 1    Expert 2    Sum")
		for i, token in enumerate(vocab.values()):
			probs = router_probs[0, i, :]
			print(f"{token:8s} {probs[0]:9.4f}   {probs[1]:9.4f}   {probs[2]:9.4f}   {probs.sum():.4f}")

	# Forward pass through MoE layer
	output = layer(batch)

	print(f"\n" + "-"*70)
	print("STEP 5: EXPERT PROCESSING & WEIGHTED COMBINATION")
	print("-"*70)
	print(f"Each selected expert processes its assigned tokens.")
	print(f"Expert outputs are weighted by routing probabilities and summed.")
	
	print(f"\n" + "-"*70)
	print("FINAL OUTPUT")
	print("-"*70)
	print(f"Output shape: {output.shape} -> (batch=1, tokens=4, emb_dim=8)")
	print(f"\nOutput tensor (first 2 tokens shown):")
	print(f"Token 0 ('The'):     {output[0, 0, :].detach().numpy()}")
	print(f"Token 1 ('weather'): {output[0, 1, :].detach().numpy()}")
	
	print(f"\n" + "="*70)
	print("SUMMARY")
	print("="*70)
	print(f"✓ Each of the 4 tokens was routed to exactly {top_k} experts")
	print(f"✓ Only {top_k} out of {num_experts} experts computed outputs per token")
	print(f"✓ Expert outputs were weighted and combined using routing probabilities")
	print(f"✓ Final output maintains shape: (1, 4, 8)")
	print("="*70)

if __name__ == "__main__":
	main()