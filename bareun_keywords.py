"""Extract search terms with the embedded Bareun server, not its cloud NLP API."""

import atexit
from functools import lru_cache
from importlib.metadata import version
import os
from pathlib import Path
import re
from textwrap import wrap

from dotenv import dotenv_values


DOMAIN_TERMS = "\ucca0\uadfc\ucf58\ud06c\ub9ac\ud2b8 \ud504\ub9ac\uc2a4\ud2b8\ub808\uc2f1 \ud6a1\uc88c\uad74 \uad6d\ubd80\uc88c\uad74 \ube44\ud2c0\ub9bc\uc88c\uad74 \uc720\ud6a8\ud3ed \uc815\ucc29\uae38\uc774 \ud56d\ubcf5\uac15\ub3c4 \uc124\uacc4\uae30\uc900\uac15\ub3c4 \uacf5\uce6d\uac15\ub3c4 \uc555\ucd95\uac15\ub3c4 \uc804\ub2e8\ubcf4\uac15\uadfc \uc804\ub2e8\uc5f0\uacb0\uc7ac \ubd80\ubaa8\uba58\ud2b8 \uc815\ubaa8\uba58\ud2b8 \ud728\ubaa8\uba58\ud2b8 \ub0b4\uc9c4\uc124\uacc4 \ud55c\uacc4\uc0c1\ud0dc \ud55c\uacc4\uc0c1\ud0dc\uc124\uacc4 \ud558\uc911\uc870\ud569 \ud65c\ud558\uc911 \uace0\uc815\ud558\uc911 \uc9c0\ubc18\ubc18\ub825 \uad50\ucd95\ubc29\ud5a5 \uc9c0\uc810\ubc18\ub825 \uc81c\ub3d9\ud558\uc911 \uc794\ub958\ubcc0\ud615 \ucd95\ubc29\ud5a5 \ud53c\ubcf5\ub450\uaed8 \uc804\ub2e8\ub9c8\ucc30 \uc9c0\ubc18\uac1c\ub7c9 \uc218\ud3c9\ubcf4\uac15\uc7ac \uc138\uc7a5\ube44".split()
STOPWORDS = frozenset("\uacbd\uc6b0 \ub2e4\uc74c \ud574\ub2f9 \uc0ac\ud56d \ub0b4\uc6a9 \uae30\uc900 \uaddc\uc815 \uad00\ub828 \uae30\ud0c0 \uc77c\ubc18 \uc774\ud558 \uc774\uc0c1 \uc774\uc804 \uc774\ud6c4 \uc774\ub0b4 \ub2f9\ud574 \uc218\uc2dd \uadf8\ub9bc \uc801\uc6a9 \uc0ac\uc6a9 \uace0\ub824 \uac80\ud1a0 \ud655\uc778 \uc0b0\uc815 \ub530\ub978 \uc758\uac70 \uc0c1\uae30 \ub3d9\uc77c \ubc29\ubc95 mm cm km kn mn mpa gpa pa kg hz kds kcs ks astm sec iii vii".split())
NOUN_TAGS = {"NNG", "NNP"}
COMPOUND_SUFFIXES = {"XSN"}
PREDICATE_SUFFIXES = {"XSV", "XSA"}
ENGINE = "bareun-baropy"
STANDARD_ID = re.compile(r"\b(?:KDS|KCS)\s*\d{2}\s*\d{2}\s*\d{2}(?!\d)", re.I)
MAX_CHARS = 12000
MAX_TEXTS = 48
DICTIONARY = "kcsc-index"


def config_key():
    if key := os.getenv("BAREUN_API_KEY"):
        return key.strip()
    here = Path(__file__).resolve().parent
    for directory in (here, here.parent):
        settings = dotenv_values(directory / ".env", interpolate=False)
        key = (settings.get("bareun_api_key") or settings.get("BAREUN_API_KEY") or "").strip()
        if key:
            return key
    raise RuntimeError("BAREUN_API_KEY is required for Bareun keyword indexing")


@lru_cache(maxsize=1)
def analyzer():
    import baropy

    client = baropy.Bareun(api_key=config_key(), threads=2, background=False,
                          cache_dir=os.getenv("BAREUN_CACHE_DIR") or None)
    atexit.register(client.release)
    try:
        client.dicts.put(DICTIONARY, cp=DOMAIN_TERMS)
    except baropy.BaropyError as exc:
        raise RuntimeError(f"Bareun dictionary setup failed ({type(exc).__name__})") from None
    return client


def retained(term):
    return (term.casefold() not in STOPWORDS
            and (len(term) >= 2 or term == "\ud6a8")
            and bool(re.fullmatch(r"[A-Za-z\uac00-\ud7a3]+", term)))


def noun_terms(pairs):
    group = []
    for word, tag in [*pairs, ("", "")]:
        if tag in NOUN_TAGS or tag in COMPOUND_SUFFIXES and group:
            group.append(word)
            continue
        if group:
            term = "".join(group)
            if tag not in PREDICATE_SUFFIXES and retained(term):
                yield term
            group.clear()
        if tag == "SL" and re.fullmatch(r"[A-Z]{2,12}", word) and retained(word):
            yield word


def term_batches(texts):
    batch, size = [], 0
    for number, text in enumerate(texts):
        clean = STANDARD_ID.sub(" ", text)
        for chunk in wrap(clean, width=MAX_CHARS, break_long_words=False, break_on_hyphens=False):
            if batch and (size + len(chunk) > MAX_CHARS or len(batch) >= MAX_TEXTS):
                yield batch
                batch, size = [], 0
            batch.append((number, chunk))
            size += len(chunk)
    if batch:
        yield batch


def extract_keyword_lists(texts):
    terms = [{} for _ in texts]
    for batch in term_batches(texts):
        import baropy

        try:
            result = analyzer().analyze([text for _, text in batch], dicts=DICTIONARY)
        except baropy.BaropyError as exc:
            raise RuntimeError(f"Bareun keyword analysis failed ({type(exc).__name__})") from None
        if result.truncated or len(result.sentences) != len(batch):
            raise RuntimeError("Bareun returned an incomplete list of analyzed texts")
        for sentence, (number, _) in zip(result.sentences, batch):
            for token in sentence.tokens:
                for term in noun_terms(token.morphemes.pairs()):
                    terms[number].setdefault(term.casefold(), term)
    return [list(row.values()) for row in terms]


def engine_metadata():
    return {"name": ENGINE, "version": version(ENGINE), "dictionary": DICTIONARY}
