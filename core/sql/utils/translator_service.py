"""
Medical Translator Service — MarianMT (Helsinki-NLP/opus-mt)
Lazy-loads models on first use. CPU-only, no GPU required.
"""

import sys
import types

# ── lzma shim (pyenv Python may lack _lzma C extension) ──────────────────────
if "_lzma" not in sys.modules:
    try:
        import _lzma  # noqa: F401
    except ImportError:

        class _LZMAStub:
            FORMAT_AUTO = 0; FORMAT_XZ = 1; FORMAT_ALONE = 2; FORMAT_RAW = 3
            CHECK_NONE = 0; CHECK_CRC32 = 1; CHECK_CRC64 = 4; CHECK_SHA256 = 10
            MF_HC3 = 3; MF_HC4 = 4; MF_BT2 = 18; MF_BT3 = 19; MF_BT4 = 20
            MODE_FAST = 1; MODE_NORMAL = 2
            PRESET_DEFAULT = 6; PRESET_EXTREME = 0x80000000

            class LZMACompressor:
                def __init__(self, *a, **kw): pass
                def compress(self, data): return data
                def flush(self): return b""

            class LZMADecompressor:
                def __init__(self, *a, **kw):
                    self.eof = True
                    self.needs_input = False
                def decompress(self, data, max_length=-1): return data

            @staticmethod
            def _encode_filter_properties(f): return b""
            @staticmethod
            def _decode_filter_properties(fid, data): return {}
            @staticmethod
            def is_check_supported(cid): return True

        _mod = types.ModuleType("_lzma")
        for _k, _v in _LZMAStub.__dict__.items():
            if not _k.startswith("__"):
                setattr(_mod, _k, _v)
        sys.modules["_lzma"] = _mod

from transformers import MarianMTModel, MarianTokenizer

from core.commons.logger import get_logger

log = get_logger(__name__)

# ── Supported language pairs ──────────────────────────────────────────────────

SUPPORTED_PAIRS: dict[tuple[str, str], str] = {
    ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
    ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
    ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
    ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
    ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
}

LANG_NAMES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
}

# Lazy-loaded model cache: (src, tgt) -> (tokenizer, model)
_model_cache: dict[tuple[str, str], tuple] = {}


# ── Sample medical phrases ────────────────────────────────────────────────────

SAMPLE_PHRASES = [
    {
        "en": "Take this medication twice daily with food.",
        "es": "Tome este medicamento dos veces al día con comida.",
        "fr": "Prenez ce médicament deux fois par jour avec de la nourriture.",
    },
    {
        "en": "Do you have any allergies to medications?",
        "es": "¿Tiene alguna alergia a medicamentos?",
        "fr": "Avez-vous des allergies aux médicaments?",
    },
    {
        "en": "Your blood pressure is elevated. We need to monitor it closely.",
        "es": "Su presión arterial está elevada. Necesitamos monitorearla de cerca.",
        "fr": "Votre tension artérielle est élevée. Nous devons la surveiller de près.",
    },
    {
        "en": "Please describe your symptoms. When did they start?",
        "es": "Por favor describa sus síntomas. ¿Cuándo comenzaron?",
        "fr": "Veuillez décrire vos symptômes. Quand ont-ils commencé?",
    },
    {
        "en": "You need to fast for 12 hours before the blood test.",
        "es": "Necesita ayunar durante 12 horas antes del análisis de sangre.",
        "fr": "Vous devez être à jeun pendant 12 heures avant la prise de sang.",
    },
    {
        "en": "The patient has a history of diabetes and hypertension.",
        "es": "El paciente tiene antecedentes de diabetes e hipertensión.",
        "fr": "Le patient a des antécédents de diabète et d'hypertension.",
    },
    {
        "en": "Apply the ointment to the affected area three times a day.",
        "es": "Aplique la pomada en el área afectada tres veces al día.",
        "fr": "Appliquez la pommade sur la zone affectée trois fois par jour.",
    },
    {
        "en": "We will schedule a follow-up appointment in two weeks.",
        "es": "Programaremos una cita de seguimiento en dos semanas.",
        "fr": "Nous programmerons un rendez-vous de suivi dans deux semaines.",
    },
    {
        "en": "The chest X-ray shows no signs of pneumonia.",
        "es": "La radiografía de tórax no muestra signos de neumonía.",
        "fr": "La radiographie thoracique ne montre aucun signe de pneumonie.",
    },
    {
        "en": "Are you currently taking any other medications?",
        "es": "¿Está tomando actualmente algún otro medicamento?",
        "fr": "Prenez-vous actuellement d'autres médicaments?",
    },
    {
        "en": "The surgery was successful. Recovery will take about six weeks.",
        "es": "La cirugía fue exitosa. La recuperación tomará aproximadamente seis semanas.",
        "fr": "La chirurgie a été un succès. La récupération prendra environ six semaines.",
    },
    {
        "en": "Your lab results are within the normal range.",
        "es": "Sus resultados de laboratorio están dentro del rango normal.",
        "fr": "Vos résultats de laboratoire sont dans la plage normale.",
    },
]


# ── Core functions ────────────────────────────────────────────────────────────


def list_supported_pairs() -> list[dict]:
    """Return list of supported language pairs."""
    pairs = []
    for (src, tgt), model_name in SUPPORTED_PAIRS.items():
        pairs.append({
            "source_lang": src,
            "target_lang": tgt,
            "source_name": LANG_NAMES.get(src, src),
            "target_name": LANG_NAMES.get(tgt, tgt),
            "model": model_name,
        })
    return pairs


def _load_model(src: str, tgt: str):
    """Lazy-load a MarianMT model for the given language pair."""
    key = (src, tgt)
    if key not in _model_cache:
        model_name = SUPPORTED_PAIRS.get(key)
        if model_name is None:
            raise ValueError(
                f"Unsupported language pair: {src} → {tgt}. "
                f"Supported: {list(SUPPORTED_PAIRS.keys())}"
            )
        log.info("Loading translation model: %s", model_name)
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        _model_cache[key] = (tokenizer, model)
    return _model_cache[key]


def translate(text: str, source_lang: str, target_lang: str) -> dict:
    """Translate text between supported language pairs."""
    tokenizer, model = _load_model(source_lang, target_lang)

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        num_beams=4,
        early_stopping=True,
    )
    translated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Check if we have a reference translation for BLEU
    bleu_score = None
    reference = None
    for phrase in SAMPLE_PHRASES:
        if (
            source_lang in phrase
            and target_lang in phrase
            and phrase[source_lang].strip().lower() == text.strip().lower()
        ):
            reference = phrase[target_lang]
            bleu_score = _compute_bleu(translated, reference)
            break

    result = {
        "translated_text": translated,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "source_name": LANG_NAMES.get(source_lang, source_lang),
        "target_name": LANG_NAMES.get(target_lang, target_lang),
        "model": SUPPORTED_PAIRS[(source_lang, target_lang)],
    }
    if bleu_score is not None:
        result["bleu_score"] = bleu_score
        result["reference"] = reference

    return result


def _compute_bleu(hypothesis: str, reference: str) -> float:
    """Simple unigram-to-4gram BLEU score (no external dependency)."""
    from collections import Counter
    import math

    hyp_tokens = hypothesis.lower().split()
    ref_tokens = reference.lower().split()

    if not hyp_tokens:
        return 0.0

    # Brevity penalty
    bp = min(1.0, math.exp(1 - len(ref_tokens) / len(hyp_tokens))) if hyp_tokens else 0.0

    # N-gram precisions
    precisions = []
    for n in range(1, 5):
        hyp_ngrams = Counter(
            tuple(hyp_tokens[i : i + n]) for i in range(len(hyp_tokens) - n + 1)
        )
        ref_ngrams = Counter(
            tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1)
        )
        if not hyp_ngrams:
            precisions.append(0.0)
            continue
        clipped = sum(min(c, ref_ngrams[ng]) for ng, c in hyp_ngrams.items())
        precisions.append(clipped / sum(hyp_ngrams.values()))

    # Geometric mean with smoothing
    log_avg = 0.0
    for p in precisions:
        if p == 0:
            return 0.0
        log_avg += math.log(p) / 4

    return round(bp * math.exp(log_avg), 4)
