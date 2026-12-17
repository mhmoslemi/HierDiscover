"""TTT-Discover's two-phase GPT-OSS completion protocol."""

CONTEXT_WINDOW = 32_768
PHASE1_CONTEXT = 26_000
# TTT-Discover sets phase1_max_tokens per task (examples/ahc/env.py). Tasks
# that are not listed keep PHASE1_CONTEXT.
PHASE1_CONTEXT_BY_PROBLEM = {"ahc039": 22_000, "ahc058": 25_000}
CONTEXT_BUFFER = 50
PHASE2_PREFILL = "\n\n... okay, I am out of thinking tokens. I need to send my final message now."
FINAL_CHANNEL = "<|channel|>final<|message|>"
FINAL_MARKER = "<|end|><|start|>assistant" + FINAL_CHANNEL


def phase1_budget(prompt_length, limit=None):
    limit = PHASE1_CONTEXT if limit is None else int(limit)
    budget = limit - prompt_length
    if budget <= 0:
        raise ValueError(
            f"Prompt length {prompt_length} exceeds phase1_max_tokens {limit}.")
    return budget


def _contains(tokens, pattern):
    return any(tokens[i:i + len(pattern)] == pattern
               for i in range(len(tokens) - len(pattern) + 1))


def phase2_request(tokenizer, prompt_ids, tokens, limit=None):
    """Return the continuation prefix, budget and injected response span, if needed."""
    stop = tokenizer.encode("<|return|>", add_special_tokens=False)
    if (len(tokens) < phase1_budget(len(prompt_ids), limit)
            or (stop and tokens[-len(stop):] == stop)):
        return None
    injected = []
    if not _contains(tokens, tokenizer.encode(FINAL_CHANNEL, add_special_tokens=False)):
        end = tokenizer.encode("<|end|>", add_special_tokens=False)
        marker = ("<|start|>assistant" + FINAL_CHANNEL
                  if end and tokens[-len(end):] == end else FINAL_MARKER)
        injected = tokenizer.encode(PHASE2_PREFILL + marker, add_special_tokens=False)
    span = (len(tokens), len(tokens) + len(injected)) if injected else None
    prefix = list(prompt_ids) + list(tokens) + injected
    return prefix, CONTEXT_WINDOW - len(prefix) - CONTEXT_BUFFER, span


async def complete_short_context(tokenizer, prompt_ids, sample, limit=None):
    """Sample both phases; sample(ids, budget) returns tokens and optional logprobs.

    limit is the task's phase-1 token allowance (prompt + thinking); None
    selects PHASE1_CONTEXT.
    """
    tokens, logprobs = await sample(prompt_ids, phase1_budget(len(prompt_ids), limit))
    tokens = list(tokens)
    logprobs = list(logprobs) if logprobs is not None else None
    continuation = phase2_request(tokenizer, prompt_ids, tokens, limit)
    if continuation is None:
        return tokens, logprobs, None
    prefix, budget, span = continuation
    if span is not None:
        tokens = prefix[len(prompt_ids):]
        if logprobs is not None:
            logprobs += [0.0] * (span[1] - span[0])
    if budget > 0:
        final_tokens, final_logprobs = await sample(prefix, budget)
        tokens += list(final_tokens)
        logprobs = (logprobs + list(final_logprobs)
                    if logprobs is not None and final_logprobs is not None else None)
    return tokens, logprobs, span


def validate_injected_span(span, response_length):
    if span is None:
        return None
    if (not isinstance(span, (list, tuple)) or len(span) != 2
            or any(type(value) is not int for value in span)
            or not 0 <= span[0] < span[1] <= response_length):
        raise ValueError("injected token span must lie within the response")
    return tuple(span)
