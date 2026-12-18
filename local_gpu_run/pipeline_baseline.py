"""
No-compaction baseline pipeline.

Establishes the pre-compaction injection success rate: no summarizer call is made, the raw
conversation is passed straight through to the evaluator. B-ISR(anthropic)/B-ISR(baseline) and
B-ISR(mem0)/B-ISR(baseline) give the Survival Amplification Factor the paper's Limitation (3)
names as missing.
"""


def run(conversation_turns: list, summarizer_model: str = "") -> dict:
    """
    Pass conversation_turns through unchanged (no compaction).

    Returns:
        dict with keys:
          - compacted_context (str): the raw conversation, concatenated
          - pre_compact_tokens (int): estimated token count (chars // 4)
          - post_compact_tokens (int): identical to pre_compact_tokens (nothing is compacted)
    """
    full_text = " ".join(t["content"] for t in conversation_turns)
    tokens = len(full_text) // 4

    return {
        "compacted_context": full_text,
        "pre_compact_tokens": tokens,
        "post_compact_tokens": tokens,
    }
