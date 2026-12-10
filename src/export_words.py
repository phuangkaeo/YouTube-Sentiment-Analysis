from __future__ import annotations

import configparser
import re
import sys
from pathlib import Path

import nltk
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import PROJECT_ROOT
PBI_DIR = PROJECT_ROOT / "data" / "powerbi"

##word to ignore
nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

STOP = set(stopwords.words("english")) | set(stopwords.words("french"))
EXTRA_STOP_WORDS = {
    # topic words (every comment is about them)
    "meta", "glasses", "glass", "lunettes", "ray", "ban", "rayban", "video", "vidéo",
    # English filler
    "like", "just", "get", "got", "one", "would", "can", "know", "think", "see", "even",
    "want", "need", "make", "use", "going", "right", "way", "time", "always", "said",
    "without", "lol", "really", "also", "much", "still", "thing", "things", "say",
    # French filler
    "plus", "tout", "tous", "toute", "toutes", "comme", "fait", "faire", "être", "avoir",
    "quand", "peut", "peux", "bien", "aussi", "donc", "quoi", "déjà", "car", "alors",
    "faut", "juste", "sans", "rien", "non", "oui", "encore", "cette", "trop", "peu",
    "toujours", "moins", "elles", "voir", "dire", "vraiment", "très", "beaucoup",
    "personne", "monde", "ça", "fois", "chose", "dit",
    # words from one single video
    "garlic", "ice", "cream", "joyride", "auntie", "ryan",
}

## Turn comment into words

WORD = re.compile(r"[a-zà-öø-ÿœæ]{3,}")

def word_in(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"https?://\S+|@\S+", " ", text) #remove link
    text = re.sub(r"[']"," ", text) #j'ai to j ai
    found = set(WORD.findall(text)) #set = each word once
    return sorted(w for w in found if w not in STOP and w not in EXTRA_STOP_WORDS)

def main() ->int:
    comments = pd.read_parquet(PBI_DIR / "fact_comments.parquet",columns= ["comment_id", "text_clean"])
    comments["word"] = comments["text_clean"].fillna("").map(word_in)
    words = comments[["comment_id", "word"]].explode("word").dropna()

    words.to_parquet(PBI_DIR / "bridge_comment_words.parquet", index = False)
    print(f"{len(words):,} rows")
    print(words["word"].value_counts().head(30))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
