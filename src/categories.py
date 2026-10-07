import re
import pandas as pd

# Mapping of all word & pseudoword stimuli
WORD_STIMULI_MAP = {
    # Short - Words
    "amer": "Short - Words", "aul": "Short - Words", "aula": "Short - Words",
    "brut": "Short - Words", "brutin": "Short - Words", "déjà": "Short - Words",
    "écho": "Short - Words", "être": "Short - Words", "fuir": "Short - Words",
    "iris": "Short - Words", "saga": "Short - Words", "sagas": "Short - Words",
    "très": "Short - Words", "unir": "Short - Words", "user": "Short - Words",

    # Short - Pseudowords
    "érul": "Short - Pseudowords", "afabu": "Short - Pseudowords", "fabu": "Short - Pseudowords",
    "inor": "Short - Pseudowords", "iqué": "Short - Pseudowords", "isan": "Short - Pseudowords",
    "muar": "Short - Pseudowords", "oufé": "Short - Pseudowords", "spac": "Short - Pseudowords",
    "stau": "Short - Pseudowords", "udre": "Short - Pseudowords", "ujar": "Short - Pseudowords",
    "zago": "Short - Pseudowords",

    # Long - Words
    "astucieux": "Long - Words", "baptiser": "Long - Words", "boulangerie": "Long - Words",
    "caoutchouc": "Long - Words", "carrelage": "Long - Words", "dorénavant": "Long - Words",
    "franchir": "Long - Words", "fréquemment": "Long - Words", "impatient": "Long - Words",
    "limonade": "Long - Words", "participer": "Long - Words", "questionner": "Long - Words",

    # Long - Pseudowords
    "birtajicer": "Long - Pseudowords", "carriloge": "Long - Pseudowords", "daurinfarue": "Long - Pseudowords",
    "frinchar": "Long - Pseudowords", "lomanube": "Long - Pseudowords", "ostéciant": "Long - Pseudowords",
    "outigieux": "Long - Pseudowords", "pannesquier": "Long - Pseudowords", "pondaser": "Long - Pseudowords",
    "pouitcheau": "Long - Pseudowords", "quimmévrant": "Long - Pseudowords", "tulanévont": "Long - Pseudowords",
}


def categorize_stimulus(text) -> str:
    """
    Categorizes a stimulus string or numeric value into one of 8 categories.
    """
    if pd.isna(text):
        return "Unknown"

    # Convert numeric values (int/float from Pandas) to clean string
    text_str = str(text).strip()
    if text_str.endswith(".0"):
        text_str = text_str[:-2]

    if not text_str:
        return "Unknown"

    # 1. Check exact word / pseudoword match
    if text_str.lower() in WORD_STIMULI_MAP:
        return WORD_STIMULI_MAP[text_str.lower()]

    # 2. Dynamic classification for numerals
    # Remove separators (apostrophe, prime symbol, spaces)
    digits_only = re.sub(r"[′'’\s]", "", text_str)

    if digits_only.isdigit():
        has_separator = bool(re.search(r"[′'’\s]", text_str))
        is_long = len(digits_only) > 5  # Short numerals are 4 digits

        if is_long:
            return "Long - Numerals with separators" if has_separator else "Long - Numerals without separators"
        else:
            return "Short - Numerals with separators" if has_separator else "Short - Numerals without separators"

    return "Unknown"


def add_category_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a 'CATEGORY' column to the DataFrame based on 'TrialTextShown'.
    """
    if "TrialTextShown" in df.columns:
        df["CATEGORY"] = df["TrialTextShown"].apply(categorize_stimulus)
    else:
        df["CATEGORY"] = "Unknown"
    return df