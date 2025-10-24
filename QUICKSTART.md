# Quick Start Guide

## Installation

### Option 1: Using uv (Recommended)

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync

# Run the example
uv run python example.py
```

### Option 2: Using pip

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install torch numpy tiktoken

# Run the example
python example.py
```

### Option 3: Using conda

```bash
# Create conda environment
conda create -n qwen python=3.11
conda activate qwen

# Install PyTorch (check pytorch.org for your system)
conda install pytorch -c pytorch

# Install other dependencies
pip install tiktoken numpy

# Run the example
python example.py
```

## Running Examples

### 1. Run the Full Demo
```bash
python example.py
```

This will:
- Initialize a small transformer model
- Show model architecture and parameter count
- Demonstrate a forward pass
- Generate sample text (random since model is untrained)

### 2. Test the MoE Layer
```bash
python -m moe
```

This tests just the Mixture of Experts layer in isolation.

## Expected Output

When you run `python example.py`, you should see:

1. **Model Architecture**: Details about the model configuration
2. **Parameter Count**: Total and active parameters
3. **Forward Pass Demo**: Shape information and sample predictions
4. **Text Generation**: Random text generation (since model is untrained)

## Next Steps

1. **Train the Model**: Implement a training loop
2. **Load Pre-trained Weights**: If available
3. **Fine-tune**: On your specific task
4. **Experiment**: Try different configurations

## Troubleshooting

### ModuleNotFoundError: No module named 'torch'
- Install PyTorch: `pip install torch`
- Or use `uv sync` to install all dependencies

### Out of Memory
- Reduce `emb_dim` or `num_layers` in config
- Reduce batch size
- Use smaller context length

### Import Errors
- Make sure you're in the project root directory
- Ensure `__init__.py` exists in the project folder

## Configuration Tips

### For CPU Testing (Fast)
```python
config = {
    "vocab_size": 1000,
    "context_length": 64,
    "emb_dim": 128,
    "num_layers": 2,
    "num_heads": 4,
    "dropout": 0.1,
    "qkv_bias": False
}
num_experts = 4
top_k = 2
```

### For Small GPU (Moderate)
```python
config = {
    "vocab_size": 32000,
    "context_length": 512,
    "emb_dim": 512,
    "num_layers": 8,
    "num_heads": 8,
    "dropout": 0.1,
    "qkv_bias": False
}
num_experts = 8
top_k = 2
```

### For Production (Requires significant compute)
```python
config = {
    "vocab_size": 50257,
    "context_length": 2048,
    "emb_dim": 2048,
    "num_layers": 24,
    "num_heads": 16,
    "dropout": 0.1,
    "qkv_bias": False
}
num_experts = 16
top_k = 2
```

