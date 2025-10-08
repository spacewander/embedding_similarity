# Embedding Similarity

A Python CLI tool to compare the semantic similarity of two texts using OpenAI embeddings.

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up environment variables:
```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key and configure other settings:
- `OPENAI_API_KEY`: Your OpenAI API key (required)
- `OPENAI_BASE_URL`: OpenAI API base URL (optional, defaults to https://api.openai.com/v1)
- `EMBEDDING_MODEL`: Embedding model name (optional, defaults to text-embedding-3-small)

## Usage

### Direct text comparison

```bash
python similarity.py "First text to compare" "Second text to compare"
```

### File comparison

```bash
python similarity.py --file file1.txt file2.txt
```

Or using the short form:

```bash
python similarity.py -f file1.txt file2.txt
```

### Examples

**Comparing direct text:**
```bash
python similarity.py "I love cats" "I adore felines"
```

**Comparing files:**
```bash
python similarity.py --file document1.txt document2.txt
```

Output:
```
Similarity: 0.8234
```

The similarity score ranges from -1 to 1, where:
- 1 means identical semantic meaning
- 0 means unrelated
- -1 means opposite meanings

## Configuration

All configuration is done via environment variables:

- **OPENAI_API_KEY**: Your OpenAI API key (required)
- **OPENAI_BASE_URL**: Custom OpenAI-compatible endpoint (optional)
- **EMBEDDING_MODEL**: Embedding model to use (optional, default: text-embedding-3-small)

Available embedding models:
- `text-embedding-3-small` (default, 1536 dimensions)
- `text-embedding-3-large` (3072 dimensions)
- `text-embedding-ada-002` (legacy, 1536 dimensions)
