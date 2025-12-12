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
- `OPENAI_API_KEY`: Your OpenAI API key (required for OpenAI)
- `OPENAI_BASE_URL`: OpenAI API base URL (optional, defaults to https://api.openai.com/v1)
- `EMBEDDING_MODEL`: OpenAI embedding model name (optional, defaults to text-embedding-3-small)
- `GEMINI_API_KEY`: Your Google Gemini API key (required for Gemini)
- `GEMINI_EMBEDDING_MODEL`: Gemini embedding model name (optional, defaults to models/text-embedding-004)

## Usage

### Direct text comparison

```bash
python similarity.py "First text to compare" "Second text to compare"
```

### Using Gemini Provider

```bash
python similarity.py --provider gemini "First text" "Second text"
```

### File comparison

```bash
python similarity.py --file file1.txt file2.txt
```

Or using the short form:

```bash
python similarity.py -f file1.txt file2.txt
```

### Using different similarity metrics

```bash
python similarity.py --metric euclidean "First text" "Second text"
```

Available metrics:
- `cosine` (default) - Cosine similarity, range [-1, 1], higher is more similar
- `dot` - Dot product, higher is more similar
- `euclidean` - Euclidean distance, lower is more similar
- `manhattan` - Manhattan distance (L1), lower is more similar
- `chebyshev` - Chebyshev distance (L∞), lower is more similar
- `pearson` - Pearson correlation, range [-1, 1], higher is more similar

### Examples

**Comparing direct text:**
```bash
python similarity.py "I love cats" "I adore felines"
```

**Comparing files:**
```bash
python similarity.py --file document1.txt document2.txt
```

**Using Euclidean distance:**
```bash
python similarity.py -m euclidean "Machine learning" "Deep learning"
```

**Combining file mode with custom metric:**
```bash
python similarity.py -f -m dot file1.txt file2.txt
```

Output:
```
Cosine similarity: 0.8234
```

The similarity score ranges from -1 to 1, where:
- 1 means identical semantic meaning
- 0 means unrelated
- -1 means opposite meanings

**Note:** For distance metrics (euclidean, manhattan, chebyshev), lower values indicate more similarity.

## Configuration

All configuration is done via environment variables:

- **OPENAI_API_KEY**: Your OpenAI API key (required for OpenAI)
- **OPENAI_BASE_URL**: Custom OpenAI-compatible endpoint (optional)
- **EMBEDDING_MODEL**: OpenAI embedding model to use (optional, default: text-embedding-3-small)
- **GEMINI_API_KEY**: Your Google Gemini API key (required for Gemini)
- **GEMINI_EMBEDDING_MODEL**: Gemini embedding model to use (optional, default: models/text-embedding-004)

Available embedding models:
- OpenAI:
  - `text-embedding-3-small` (default, 1536 dimensions)
  - `text-embedding-3-large` (3072 dimensions)
  - `text-embedding-ada-002` (legacy, 1536 dimensions)
- Gemini:
  - `models/text-embedding-004` (default, 768 dimensions)
  - `models/embedding-001` (legacy)
