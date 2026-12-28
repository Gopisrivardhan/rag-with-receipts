import json
import urllib.request

from . import config


def load() -> tuple[list[str], list[tuple[str, int]]]:
    """Return passages and (question, index of the correct passage) pairs."""
    if not config.DATA_FILE.exists():
        config.DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(config.DATA_URL, config.DATA_FILE)
    passages, questions = [], []
    for article in json.loads(config.DATA_FILE.read_text(encoding="utf-8"))["data"]:
        for paragraph in article["paragraphs"]:
            questions += [(q["question"], len(passages))
                          for q in paragraph["qas"] if not q["is_impossible"]]
            passages.append(paragraph["context"])
    return passages, questions
