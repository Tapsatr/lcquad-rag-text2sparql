import re


class BaseModelHandler:
    def prepare_tokenizer(self, tokenizer):
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def extract_sparql(self, raw_output: str) -> str:
        raise NotImplementedError

    # Back-compat alias used by shared helpers
    def extract_sql(self, raw_output: str) -> str:
        return self.extract_sparql(raw_output)


def _extract_code_block(cleaned: str) -> str:
    """Prefer ```sparql blocks, then any fenced block, then raw text."""
    sparql_match = re.search(r"```(?:sparql|SPARQL)\s*\n(.*?)\n```", cleaned, re.DOTALL)
    if sparql_match:
        return sparql_match.group(1).strip()

    any_match = re.search(r"```[a-zA-Z]*\s*\n(.*?)\n```", cleaned, re.DOTALL)
    if any_match:
        return any_match.group(1).strip()

    unclosed = re.search(r"```(?:sparql|SPARQL|[a-zA-Z]*)\s*\n(.*)", cleaned, re.DOTALL)
    if unclosed:
        return unclosed.group(1).strip()

    # Heuristic: first SELECT/ASK/CONSTRUCT/DESCRIBE to end
    kw = re.search(
        r"\b(SELECT|ASK|CONSTRUCT|DESCRIBE)\b.*",
        cleaned,
        re.IGNORECASE | re.DOTALL,
    )
    if kw:
        return kw.group(0).strip()

    return cleaned


class QwenHandler(BaseModelHandler):
    def extract_sparql(self, raw_output: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()
        return _extract_code_block(cleaned)


class GemmaHandler(BaseModelHandler):
    def prepare_tokenizer(self, tokenizer):
        return tokenizer

    def extract_sparql(self, raw_output: str) -> str:
        cleaned = re.sub(
            r"<\|channel\|>thought\n.*?<\|channel\|>",
            "",
            raw_output,
            flags=re.DOTALL,
        )
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
        return _extract_code_block(cleaned)


def get_model_handler(model_name: str) -> BaseModelHandler:
    if "gemma" in model_name.lower():
        return GemmaHandler()
    return QwenHandler()
