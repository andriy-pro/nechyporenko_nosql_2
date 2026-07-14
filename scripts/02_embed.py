import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Перетворюємо кожну статтю з parquet на числовий вектор (embedding) моделлю SPECTER2.
# Результат — масив форми (10000, 768): i-й рядок масиву відповідає i-му рядку parquet.
INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def load_dataframe(path: str = INPUT_FILE) -> pd.DataFrame:
    return pd.read_parquet(path)


def build_texts(df: pd.DataFrame) -> list[str]:
    # Модель навчена на форматі "заголовок [SEP] анотація" — порядок рядків
    # датафрейму зберігається, щоб ембеддинги вирівнювалися з df за індексом.
    return [
        f"{title} [SEP] {abstract}"
        for title, abstract in zip(df["title"], df["abstract"])
    ]


def load_model(name: str = MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(name)


def encode_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    # batch_size=64 обробляє тексти партіями замість усіх одразу; normalize_embeddings=True
    # дає вектори одиничної довжини — саме завдяки цьому cosine, dot product і L2
    # далі ранжують документи однаково.
    return model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )


def main() -> None:
    df = load_dataframe()
    texts = build_texts(df)

    model = load_model()
    embeddings = encode_texts(model, texts)

    print(f"Оброблено текстів: {len(texts)}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
    print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0])}")

    # Зберігаємо в бінарний NumPy-файл: він компактний, швидко читається наступними
    # скриптами, а порядок рядків масиву і є зв'язком з рядками parquet.
    os.makedirs("embeddings", exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)
    print(f"Збережено в {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
