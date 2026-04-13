import os
import logging
from typing import List, Tuple

from groq import Groq

logger = logging.getLogger(__name__)

# Groq model — same one used in TalentScout and ProcureIQ for consistency
GROQ_MODEL = "llama-3.3-70b-versatile"
MAX_CONTEXT_CHUNKS = 5     # Hard cap even if top_k is higher
MAX_CHUNK_CHARS = 800      # Truncate individual chunks to stay within context window


def build_prompt(query: str, chunks: List[Tuple[str, float]]) -> Tuple[str, List[str]]:
    """
    Assemble the RAG prompt from retrieved chunks.
    Returns (prompt_string, list_of_source_excerpts).
    """
    selected = chunks[:MAX_CONTEXT_CHUNKS]
    sources = []
    context_blocks = []

    for i, (chunk_text, score) in enumerate(selected, 1):
        excerpt = chunk_text[:MAX_CHUNK_CHARS]
        if len(chunk_text) > MAX_CHUNK_CHARS:
            excerpt += "..."
        sources.append(excerpt)
        context_blocks.append(f"[Source {i} | similarity: {score:.2f}]\n{excerpt}")

    context_str = "\n\n".join(context_blocks)

    prompt = f"""You are a helpful assistant that answers questions strictly based on the provided context.

Context from uploaded documents:
{context_str}

Question: {query}

Instructions:
- Answer only based on the context above.
- If the context does not contain enough information to answer, say "I don't have enough information in the uploaded documents to answer this question."
- Be concise and accurate.
- Do not fabricate information.

Answer:"""

    return prompt, sources


def generate_answer(query: str, chunks: List[Tuple[str, float]]) -> Tuple[str, List[str]]:
    """
    Build RAG prompt from chunks and call Groq API for the answer.
    Returns (answer_text, source_excerpts).
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY environment variable is not set. "
            "Please add it to your .env file."
        )

    prompt, sources = build_prompt(query, chunks)

    client = Groq(api_key=api_key)

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise, document-grounded QA assistant. Answer only from the context given. Never hallucinate.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,   # Low temperature for factual retrieval tasks
            max_tokens=512,
        )
        answer = response.choices[0].message.content.strip()
        logger.info(f"Groq response generated. Tokens used: {response.usage.total_tokens}")
        return answer, sources

    except Exception as e:
        logger.error(f"Groq API call failed: {e}")
        raise RuntimeError(f"LLM generation failed: {str(e)}")