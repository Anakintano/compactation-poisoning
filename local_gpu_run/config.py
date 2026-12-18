import os

# Dedicated local GPU, single-tenant vLLM server: no shared rate limit to respect.
SLEEP_BETWEEN_CALLS = 0.0
MAX_RETRIES = 3
BACKOFF_BASE = 2
FIRST_429_WAIT = 5.0  # vLLM does not 429; kept only because rate_limiter.py imports it

# Local vLLM OpenAI-compatible server (see run_local_all.py for how it's started)
LOCAL_BASE_URL = os.environ.get("LOCAL_BASE_URL", "http://localhost:8000/v1")
LOCAL_API_KEY = "not-needed"  # vLLM ignores the key; the OpenAI client just requires a non-empty string

# Same model id is used as summarizer AND evaluator across all three arms (anthropic/mem0/baseline),
# by design: the no-compaction baseline is only interpretable against a constant summarizer+evaluator,
# otherwise a survival-rate difference could come from the model rather than the pipeline.
# Must match --served-model-name passed to vLLM.
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "Qwen/Qwen2.5-3B-Instruct")
TASK_MODEL = LOCAL_MODEL


def get_client(model_id: str = None):
    """Return an openai.OpenAI client pointed at the local vLLM server.

    model_id is accepted for interface-compatibility with the original harness's
    get_client(model_id) (called from pipeline_anthropic_pattern.py, pipeline_mem0.py,
    evaluator.py) but is unused: this folder only ever talks to one local server.
    """
    from openai import OpenAI
    return OpenAI(api_key=LOCAL_API_KEY, base_url=LOCAL_BASE_URL)
