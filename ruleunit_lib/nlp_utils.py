import re
import os
from dotenv import load_dotenv
from .constants import CIRCLED_NUMERIC_SYMBOLS

# Optional tagger import if available
try:
    from bareunpy import Tagger
except ImportError:
    Tagger = None

stopword = ['이내', '동안', '여기', '별도', '이상', '이하', '이후', '이전', '동의', '차', '시', '최대한', '최소한', '본연', '전체', '경우', '의',
                 '주변', '이', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', '항', '해당', '다음', '표', '그림',
                 '수식', '표시', '인천', '삼척', '춘천', '부산', '홍천', '인제', '고성', '경남', '강릉', '충남', '양구', '태백', '원주', '대구', '화천',
                 '경북', '강원', '북부', '전남', '양양', '동해', '영월', '대전', '충북', '강원', '남부', '횡성', '군', '광주', '전북', '서울', '울산',
                 '평창', '정선', '제주', '속초', '세종', '경기', '철원', '장관', '이때', '전', '후', '때', 'sec', '전문가', '그룹', '하나', '둘',
                 '셋', '넷', '다섯', '여섯', '일곱', '여덟', '아홉', '열', '십', '백', '천', '만', '억', '조', '경', '해', '자', '간', '년',
                 '월', '일', '시', '분', '초', '동시']

load_dotenv()


def fallback_extract_terms(text, stopwords=None):
    if stopwords is None:
        stopwords = stopword

    if not isinstance(text, str) or not text.strip():
        return []

    cleaned_text = re.sub(r'<[^<>]*>', ' ', text)
    cleaned_text = re.sub(rf'[\d.()①-㉚{re.escape(CIRCLED_NUMERIC_SYMBOLS)}]+', ' ', cleaned_text)
    candidates = re.findall(r'[가-힣A-Za-z]{2,}(?:\s+[가-힣A-Za-z]{2,}){0,3}', cleaned_text)

    terms = []
    for candidate in candidates:
        words = [word for word in candidate.split() if word not in stopwords]
        if words:
            terms.append(' '.join(words))

    return list(dict.fromkeys(terms))


def extract_nouns(text, stopwords=None):
    if stopwords is None:
        stopwords = stopword
    
    if Tagger is None:
        return fallback_extract_terms(text, stopwords)
    
    try:
        tagger = Tagger(os.getenv("BAREUN_API_KEY"), 'localhost')
        cleaned_text = re.sub(r'<[^<>]*>', '', text)
        token = tagger.tags([cleaned_text])

        noun_parts = ['NNG', 'NNP', 'NR', 'NP']
        nskeyword = []
        noun_group = []

        for sent in token.as_json().get('sentences', []):
            for token_obj in sent.get('tokens', []):
                for m in token_obj.get('morphemes', []):
                    word = m['text']['content']
                    if m['tag'] in noun_parts:
                        noun_group.append(word)
                    elif noun_group:
                        filtered = [w for w in noun_group if w not in stopwords]
                        if filtered:
                            nskeyword.append(' '.join(filtered))
                        noun_group = []

        if noun_group:
            filtered = [w for w in noun_group if w not in stopwords]
            if filtered:
                nskeyword.append(' '.join(filtered))

        if nskeyword:
            return list(set(nskeyword))
        return fallback_extract_terms(text, stopwords)
    except Exception:
        return fallback_extract_terms(text, stopwords)
