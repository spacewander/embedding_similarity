#!/usr/bin/env python3
"""
CLI tool to compare semantic similarity of two texts using OpenAI embeddings.
"""

import argparse
import os
import sys
from typing import List
import time

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
import google.generativeai as genai


def get_embedding(client: OpenAI, text: str, model: str) -> List[float]:
    """
    Get embedding vector for a given text using OpenAI API.

    Args:
        client: OpenAI client instance
        text: Text to embed
        model: Embedding model name

    Returns:
        List of floats representing the embedding vector
    """
    text = text.replace("\n", " ")
    now = time.time()
    response = client.embeddings.create(input=[text], model=model)
    elapsed = time.time() - now
    print(f"Embedding retrieved in {elapsed:.2f} seconds. Return date: {len(response.data[0].embedding)}", file=sys.stderr)
    return response.data[0].embedding


def get_gemini_embedding(text: str, model: str) -> List[float]:
    """
    Get embedding vector for a given text using Google Gemini API.

    Args:
        text: Text to embed
        model: Embedding model name

    Returns:
        List of floats representing the embedding vector
    """
    text = text.replace("\n", " ")
    now = time.time()
    result = genai.embed_content(
        model=model,
        content=text,
        task_type="retrieval_document"
    )
    elapsed = time.time() - now
    embedding = result['embedding']
    print(f"Embedding retrieved in {elapsed:.2f} seconds. Return date: {len(embedding)}", file=sys.stderr)
    return embedding


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate cosine similarity between two vectors.

    Args:
        vec1: First embedding vector
        vec2: Second embedding vector

    Returns:
        Cosine similarity score between -1 and 1
    """
    vec1_array = np.array(vec1)
    vec2_array = np.array(vec2)

    dot_product = np.dot(vec1_array, vec2_array)
    norm1 = np.linalg.norm(vec1_array)
    norm2 = np.linalg.norm(vec2_array)

    return dot_product / (norm1 * norm2)


def dot_product_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate dot product between two vectors.

    Args:
        vec1: First embedding vector
        vec2: Second embedding vector

    Returns:
        Dot product value
    """
    return np.dot(np.array(vec1), np.array(vec2))


def euclidean_distance(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate Euclidean distance between two vectors.

    Args:
        vec1: First embedding vector
        vec2: Second embedding vector

    Returns:
        Euclidean distance (lower is more similar)
    """
    return np.linalg.norm(np.array(vec1) - np.array(vec2))


def manhattan_distance(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate Manhattan distance between two vectors.

    Args:
        vec1: First embedding vector
        vec2: Second embedding vector

    Returns:
        Manhattan distance (lower is more similar)
    """
    return np.sum(np.abs(np.array(vec1) - np.array(vec2)))


def chebyshev_distance(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate Chebyshev distance between two vectors.

    Args:
        vec1: First embedding vector
        vec2: Second embedding vector

    Returns:
        Chebyshev distance (lower is more similar)
    """
    return np.max(np.abs(np.array(vec1) - np.array(vec2)))


def pearson_correlation(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate Pearson correlation coefficient between two vectors.

    Args:
        vec1: First embedding vector
        vec2: Second embedding vector

    Returns:
        Pearson correlation coefficient between -1 and 1
    """
    return np.corrcoef(vec1, vec2)[0, 1]


def calculate_similarity(vec1: List[float], vec2: List[float], metric: str) -> float:
    """
    Calculate similarity/distance between two vectors using specified metric.

    Args:
        vec1: First embedding vector
        vec2: Second embedding vector
        metric: Similarity metric to use

    Returns:
        Similarity or distance score
    """
    metrics = {
        'cosine': cosine_similarity,
        'dot': dot_product_similarity,
        'euclidean': euclidean_distance,
        'manhattan': manhattan_distance,
        'chebyshev': chebyshev_distance,
        'pearson': pearson_correlation,
    }

    return metrics[metric](vec1, vec2)


def read_text_input(text_or_path: str, is_file: bool) -> str:
    """
    Read text from either a direct string or a file.

    Args:
        text_or_path: Text string or file path
        is_file: Whether to treat input as a file path

    Returns:
        Text content as string
    """
    if is_file:
        try:
            with open(text_or_path, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            print(f"Error: File not found: {text_or_path}", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"Error reading file {text_or_path}: {e}", file=sys.stderr)
            sys.exit(1)
    return text_or_path


def main():
    """Main function to run the CLI tool."""
    # Load environment variables
    load_dotenv()

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Compare semantic similarity of two texts using OpenAI embeddings."
    )
    parser.add_argument("text1", help="First text to compare (or file path with --file)")
    parser.add_argument("text2", help="Second text to compare (or file path with --file)")
    parser.add_argument(
        "-f", "--file",
        action="store_true",
        help="Treat arguments as file paths instead of direct text"
    )
    parser.add_argument(
        "-m", "--metric",
        choices=['cosine', 'dot', 'euclidean', 'manhattan', 'chebyshev', 'pearson'],
        default='cosine',
        help="Similarity/distance metric to use (default: cosine)"
    )
    parser.add_argument(
        "-p", "--provider",
        choices=['openai', 'gemini'],
        default='openai',
        help="Embedding provider to use (default: openai)"
    )

    args = parser.parse_args()

    # Read text from arguments or files
    text1 = read_text_input(args.text1, args.file)
    text2 = read_text_input(args.text2, args.file)

    try:
        if args.provider == 'openai':
            # Get configuration from environment variables
            api_key = os.getenv("OPENAI_API_KEY")
            base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
            model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

            # Validate API key
            if not api_key:
                print("Error: OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
                print("Please set it in your .env file or environment.", file=sys.stderr)
                sys.exit(1)

            # Initialize OpenAI client
            # You could also try other vendors if you have OpenAI-compatible proxy set up with base_url.
            client = OpenAI(api_key=api_key, base_url=base_url)

            # Get embeddings for both texts
            embedding1 = get_embedding(client, text1, model)
            embedding2 = get_embedding(client, text2, model)

        elif args.provider == 'gemini':
            api_key = os.getenv("GEMINI_API_KEY")
            model = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")

            if not api_key:
                print("Error: GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
                print("Please set it in your .env file or environment.", file=sys.stderr)
                sys.exit(1)

            genai.configure(api_key=api_key)

            embedding1 = get_gemini_embedding(text1, model)
            embedding2 = get_gemini_embedding(text2, model)

        # Calculate similarity using selected metric
        result = calculate_similarity(embedding1, embedding2, args.metric)

        # Output the result with appropriate label
        if args.metric in ['euclidean', 'manhattan', 'chebyshev']:
            print(f"{args.metric.capitalize()} distance: {result:.4f}")
        else:
            print(f"{args.metric.capitalize()} similarity: {result:.4f}")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
