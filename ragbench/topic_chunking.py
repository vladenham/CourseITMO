from collections import defaultdict
from collections.abc import Iterator

from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from .chunking import Span, natural_units, token_count

TOPIC_BASED = "topic_based"
TOPIC_COUNT = 2
TOPIC_MAX_TOKENS = 512
TOPIC_SEED = 42
SEPARATOR = "\n\n"


def topic_spans(text: str, sentences: list[Span], maximum: int = TOPIC_MAX_TOKENS) -> Iterator[tuple[Span, ...]]:
    sentences = [(left, right) for left, right in sentences if text[left:right].strip()]
    groups: dict[int, list[Span]] = defaultdict(list)
    if len(sentences) > 1:
        contents = [text[left:right] for left, right in sentences]
        vectorizer = CountVectorizer(stop_words="english")
        analyzer = vectorizer.build_analyzer()
        if any(analyzer(sentence) for sentence in contents):
            counts = vectorizer.fit_transform(contents)
            lda = LatentDirichletAllocation(n_components=TOPIC_COUNT, random_state=TOPIC_SEED)
            for sentence, label in zip(sentences, lda.fit_transform(counts).argmax(axis=1), strict=True):
                groups[int(label)].append(sentence)
    if not groups and sentences:
        groups[0] = sentences

    for group in groups.values():
        buffer: list[Span] = []
        for start, end in group:
            for left, right in natural_units(text, start, end, maximum):
                if not text[left:right].strip():
                    continue
                if buffer and buffer[-1][1] == left:
                    candidate = [*buffer[:-1], (buffer[-1][0], right)]
                else:
                    candidate = [*buffer, (left, right)]
                if buffer and token_count(SEPARATOR.join(text[a:b] for a, b in candidate)) > maximum:
                    yield tuple(buffer)
                    buffer = [(left, right)]
                else:
                    buffer = candidate
        if buffer:
            yield tuple(buffer)
