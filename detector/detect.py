import regex as re

# ---------- helpers ----------
SCRIPT_TO_LANG = {
    "Arabic": "Arabic",
    "Devanagari": "Hindi",
    "Tamil": "Tamil",
    "Thai": "Thai",
    "Hangul": "Korean",
    "Cyrillic": "Russian",
    "Han": "Chinese",
    "Hiragana": "Japanese",
    "Katakana": "Japanese",
}

def detect_script(token):
    for script, lang in SCRIPT_TO_LANG.items():
        if re.search(fr"\p{{Script={script}}}", token):
            return lang
    return None

def tokenize(text):
    return re.findall(r"\p{L}+", text)


# ---------- main function ----------
def detect_words(
    text,
    model,
    threshold=0.10,
    min_len=1
):
    words = tokenize(text)
    results = []

    latin_words = []
    latin_indices = []

    for i, w in enumerate(words):
        script_lang = detect_script(w)

        if script_lang:
            # deterministic script language
            results.append((w, [(script_lang, 1.0)]))
        elif len(w) < min_len:
            # too short → no signal
            results.append((w, []))
        else:
            latin_indices.append(i)
            latin_words.append(w)
            results.append(None)

    if latin_words:
        X = model.named_steps["vec"].transform(latin_words)
        probs = model.named_steps["clf"].predict_proba(X)
        classes = model.named_steps["clf"].classes_

        for idx, word_idx in enumerate(latin_indices):
            word_probs = [
                (lang, float(p))
                for lang, p in zip(classes, probs[idx])
                if p >= threshold
            ]

            word_probs.sort(key=lambda x: x[1], reverse=True)
            results[word_idx] = (words[word_idx], word_probs)

    return results
