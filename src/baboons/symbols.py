"""Khmer and English text → the 178 symbols of the pretrained StyleTTS 2 (LibriTTS) model.

English words become IPA, as the model was pretrained on. Khmer keeps its spelling: each character
gets one symbol of its own, the nearest sound where there is one, because a phonemizer's mistakes
made the Samleng voice clearly worse. Text arrives in spoken form (numbers and abbreviations
already written out by Samleng's front end).
"""

import re

from baboons.cmudict import pronunciations

PUNCTUATION = ';:,.!?¡¿—…"«»“” '
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
IPA = (
    "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢ"
    "ǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
)
SYMBOLS = set(PUNCTUATION + LETTERS + IPA)
# Same numbering as the pretrained model: a repeated symbol keeps its last position.
MASK = "M"  # PL-BERT's sign for a hidden symbol, so no text may use it
TABLE = {c: i for i, c in enumerate("$" + PUNCTUATION + LETTERS + IPA)}

KHMER = dict(
    zip(
        "កខគឃងចឆជឈញដឋឌឍណតថទធនបផពភមយរលវសហឡអ",
        "kxɡɣŋcɕɟʑɲɗʈɖɽɳtθdðnɓɸpβmjrlʋshɭʔ",
        strict=True,
    )
) | dict(
    zip(
        "ាិីឹឺុូួើឿៀេែៃោៅំះៈ",
        "aɪiɨɯʊuɵɤɘɛeæɐoɔɴħʕ",
        strict=True,
    )
) | dict(
    zip(
        "៉៊់៌៍៎៏័៑្៝ឥឦឧឩឪឫឬឭឮឯឰឱឲឳឝឞៗ",
        "ʼʱˑʴ˞↑↗ʲ→ʷˤIYUOWRQLNEAXZVSCʘ",
        strict=True,
    )
)  # fmt: skip
PUNCT = {"។": ".", "៕": ".", "៖": ":", "៙": "", "៚": "."}

# ARPAbet → IPA as espeak writes American English, the pretraining text.
ARPA = {
    "AA": "ɑː", "AE": "æ", "AH": "ʌ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "B": "b", "CH": "tʃ",
    "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɜː", "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h",
    "IH": "ɪ", "IY": "iː", "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
    "OW": "oʊ", "OY": "ɔɪ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ",
    "UH": "ʊ", "UW": "uː", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}  # fmt: skip
WEAK = {"AH0": "ə", "ER0": "ɚ"}
_ENGLISH = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def english_ipa(word: str) -> str | None:
    """IPA with stress marks before the vowel; None if the word is not in CMUdict."""
    phones = pronunciations().get(word.lower())
    if not phones:
        return None
    out = ""
    for p in phones:
        base, stress = p.rstrip("012"), p[-1]
        out += {"1": "ˈ", "2": "ˌ"}.get(stress, "") + WEAK.get(p, ARPA[base])
    return out


def to_symbols(text: str) -> tuple[str, list[str]]:
    """The model's input for one line, and the English words that have no pronunciation."""
    missing: list[str] = []

    def english(m: re.Match) -> str:
        ipa = english_ipa(m[0])
        if ipa is None:
            missing.append(m[0])
            return ""
        return f" {ipa} "

    table = KHMER | PUNCT
    out = "".join(
        part if i % 2 else "".join(table.get(c, c if c in PUNCTUATION else "") for c in part)
        for i, part in enumerate(_split(text, english))
    )
    out = re.sub(r"\s+", " ", out)
    return re.sub(r" ([,.!?:;])", r"\1", out).strip(), missing


def _split(text: str, english) -> list[str]:
    """Khmer and English parts in turn, English already converted."""
    parts, at = [], 0
    for m in _ENGLISH.finditer(text):
        parts += [text[at : m.start()], english(m)]
        at = m.end()
    return [*parts, text[at:]]


def to_ids(symbols: str) -> list[int]:
    return [TABLE[c] for c in symbols]
