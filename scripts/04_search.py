import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# Частина 3: семантичний пошук у Pinecone, фільтри за метаданими та локальне порівняння
# трьох метрик (cosine, dot product, L2) на тих самих збережених ембеддингах.
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5
INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
VECTOR_DIM = 768
METRIC_TOLERANCE = 2e-6

PURE_QUERY = "teaching machines to recognize objects in pictures"
RL_QUERY = "reinforcement learning for robotic control"
OLDER_WORK_QUERY = "quantum field theory and particle physics calculations"


def load_local_data() -> pd.DataFrame:
    """Читає локальний parquet — джерело повного тексту анотацій та року/категорії для перевірок."""
    return pd.read_parquet(INPUT_PARQUET)


def build_lookup(df: pd.DataFrame) -> dict:
    """Формує словник arxiv_id -> рядок parquet, щоб пов'язати результат пошуку з повним джерелом."""
    return {row["id"]: row for _, row in df.iterrows()}


def load_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def encode_query(model: SentenceTransformer, text: str) -> np.ndarray:
    """Кодує запит у нормалізований вектор і перевіряє його коректність до відправлення в Pinecone."""
    embedding = model.encode([text], normalize_embeddings=True)[0]
    if embedding.shape[0] != VECTOR_DIM:
        raise ValueError(f"Очікується розмірність {VECTOR_DIM}, отримано {embedding.shape[0]}")
    if not np.all(np.isfinite(embedding)):
        raise ValueError("Вектор запиту містить нескінченні або NaN значення")
    norm = float(np.linalg.norm(embedding))
    if not (0.999 <= norm <= 1.001):
        raise ValueError(f"Норма вектора запиту поза межами [0.999, 1.001]: {norm}")
    return embedding


def to_query_vector(embedding: np.ndarray) -> list:
    """Перетворює вектор на звичайний список — лише на межі виклику Pinecone."""
    return embedding.tolist()


def run_query(index, vector: list, filter_dict: dict | None = None, top_k: int = TOP_K) -> list:
    """Виконує пошук у дефолтному namespace і повертає список збігів."""
    # include_metadata=True — метадані потрібні для виводу та перевірки фільтрів;
    # include_values=False — самі вектори у відповіді зайві, тому їх не завантажуємо.
    response = index.query(
        vector=vector,
        top_k=top_k,
        include_metadata=True,
        include_values=False,
        filter=filter_dict,
    )
    return response.matches


def validate_matches(matches: list) -> None:
    """Перевіряє, що кожен score скінченний і належить діапазону косинусної схожості."""
    for match in matches:
        if not np.isfinite(match.score):
            raise ValueError(f"Нескінченний або NaN score для {match.id}")
        if not (-1.0001 <= match.score <= 1.0001):
            raise ValueError(f"Score поза межами косинусної схожості для {match.id}: {match.score}")


def _fragment(text: str, max_chars: int = 160) -> str:
    """Нормалізує пробіли та обрізає текст до короткого однорядкового фрагмента."""
    normalized = re.sub(r"\s+", " ", str(text)).strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rstrip() + "…"


def format_result(rank: int, match, lookup: dict) -> str:
    """Формує один рядок виводу з рангом, score, назвою, категорією, роком і фрагментом анотації."""
    meta = match.metadata
    arxiv_id = meta.get("arxiv_id")
    title = meta.get("title")
    category = meta.get("category")
    year = meta.get("year")
    if not arxiv_id or not title or not category or year is None:
        raise RuntimeError(f"Результат {match.id}: відсутні обов'язкові поля метаданих для відображення")
    if arxiv_id not in lookup:
        raise RuntimeError(f"Результат {match.id}: arxiv_id відсутній у локальному parquet-джерелі")
    # Фрагмент анотації завжди береться з локального parquet, а не з обрізаних метаданих Pinecone.
    fragment = _fragment(lookup[arxiv_id]["abstract"])
    return (
        f"{rank}. score={match.score:.4f} | {title} | "
        f"{category} | {int(year)} | {fragment}"
    )


def print_matches(matches: list, lookup: dict) -> None:
    for rank, match in enumerate(matches, start=1):
        print(format_result(rank, match, lookup))


def current_year_range() -> tuple[int, int]:
    """Останні п'ять календарних років, обчислені на момент запуску."""
    current_year = datetime.now().year
    return current_year - 4, current_year


def dataset_year_range(df: pd.DataFrame) -> tuple[int, int]:
    """Останні п'ять років у межах фактичного датасету — доповнення до буквального фільтра."""
    max_year = int(df["year"].max())
    return max_year - 4, max_year


def run_pure_semantic(index, model, lookup: dict) -> list:
    print(f"\n=== Чистий семантичний пошук: \"{PURE_QUERY}\" ===")
    vector = to_query_vector(encode_query(model, PURE_QUERY))
    matches = run_query(index, vector)
    validate_matches(matches)
    if len(matches) != 5:
        raise RuntimeError(f"Очікувалось 5 результатів чистого пошуку, отримано {len(matches)}")
    print_matches(matches, lookup)
    return matches


# Фільтр A навмисно показано двома варіантами: буквальний бере останні 5 календарних
# років на момент запуску і чесно повертає порожній результат (усі статті датасету —
# 2007 року), а додатковий нижче — те саме вікно, але відлічене від фактичних даних.
def run_filter_a_literal(index, model, df: pd.DataFrame, lookup: dict) -> list:
    start_year, end_year = current_year_range()
    print(
        f"\n=== Фільтр A (буквальний): reinforcement learning, cs.LG, "
        f"{start_year}–{end_year} ==="
    )
    vector = to_query_vector(encode_query(model, RL_QUERY))
    filter_dict = {"category": {"$eq": "cs.LG"}, "year": {"$gte": start_year, "$lte": end_year}}
    matches = run_query(index, vector, filter_dict=filter_dict)
    validate_matches(matches)
    for match in matches:
        meta = match.metadata
        if meta.get("category") != "cs.LG" or not (start_year <= int(meta.get("year")) <= end_year):
            raise RuntimeError(f"Результат {match.id} порушує умови фільтра A")
    # Для прийнятого фіксованого датасету всі роки — 2007, тому будь-який непорожній
    # результат у вікні останніх календарних років означає розбіжність джерела/індексу.
    if matches:
        raise RuntimeError(
            f"Очікувалось 0 результатів буквального фільтра A для прийнятого датасету, "
            f"отримано {len(matches)} — можлива розбіжність джерела або індексу"
        )
    dataset_min_year, dataset_max_year = int(df["year"].min()), int(df["year"].max())
    year_span = (
        f"{dataset_min_year} року" if dataset_min_year == dataset_max_year
        else f"{dataset_min_year}–{dataset_max_year} років"
    )
    print(
        f"Результатів немає: увесь прийнятий датасет містить лише статті {year_span}, "
        f"тому буквальне вікно {start_year}–{end_year} не перетинається з наявними даними."
    )
    return matches


def run_filter_a_supplementary(index, model, df: pd.DataFrame, lookup: dict) -> list:
    start_year, end_year = dataset_year_range(df)
    print(
        f"\n=== Фільтр A (додатково, відносно датасету): reinforcement learning, cs.LG, "
        f"{start_year}–{end_year} (останні 5 років у межах наявних даних) ==="
    )
    vector = to_query_vector(encode_query(model, RL_QUERY))
    filter_dict = {"category": {"$eq": "cs.LG"}, "year": {"$gte": start_year, "$lte": end_year}}
    matches = run_query(index, vector, filter_dict=filter_dict)
    validate_matches(matches)
    if len(matches) != 5:
        raise RuntimeError(f"Очікувалось 5 результатів додаткового фільтра A, отримано {len(matches)}")
    for match in matches:
        meta = match.metadata
        if meta.get("category") != "cs.LG" or not (start_year <= int(meta.get("year")) <= end_year):
            raise RuntimeError(f"Результат {match.id} порушує умови додаткового фільтра A")
    print_matches(matches, lookup)
    return matches


def run_filter_b(index, model, lookup: dict) -> list:
    print(f"\n=== Фільтр B: старіші статті (year < 2015), без обмеження категорії ===")
    vector = to_query_vector(encode_query(model, OLDER_WORK_QUERY))
    filter_dict = {"year": {"$lt": 2015}}
    matches = run_query(index, vector, filter_dict=filter_dict)
    validate_matches(matches)
    if len(matches) != 5:
        raise RuntimeError(f"Очікувалось 5 результатів фільтра B, отримано {len(matches)}")
    for match in matches:
        if int(match.metadata.get("year")) >= 2015:
            raise RuntimeError(f"Результат {match.id} порушує умову year < 2015")
    print_matches(matches, lookup)
    return matches


def load_all_embeddings(df: pd.DataFrame) -> np.ndarray:
    """Завантажує всі локальні ембеддинги і перевіряє їх узгодженість із parquet перед обчисленнями."""
    embeddings = np.load(INPUT_EMBEDDINGS)
    if embeddings.shape != (len(df), VECTOR_DIM):
        raise RuntimeError(
            f"Форма локальних ембеддингів {embeddings.shape} не відповідає очікуваній "
            f"({len(df)}, {VECTOR_DIM}) — можлива розбіжність із parquet"
        )
    if not np.all(np.isfinite(embeddings)):
        raise RuntimeError("Локальні ембеддинги містять нескінченні або NaN значення")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.all((norms >= 0.999) & (norms <= 1.001)):
        raise RuntimeError("Норми локальних ембеддингів виходять за межі [0.999, 1.001]")
    return embeddings


def compute_local_metrics(embeddings: np.ndarray, query: np.ndarray) -> dict:
    """Обчислює cosine similarity, dot product і L2-відстань запиту проти всіх локальних ембеддингів."""
    if embeddings.ndim != 2 or embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(
            f"Очікується 2D-масив ембеддингів з розмірністю {VECTOR_DIM}, отримано форму {embeddings.shape}"
        )
    if query.ndim != 1 or query.shape[0] != VECTOR_DIM:
        raise ValueError(
            f"Очікується 1D-вектор запиту довжиною {VECTOR_DIM}, отримано форму {query.shape}"
        )
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("Масив ембеддингів містить нескінченні або NaN значення")
    if not np.all(np.isfinite(query)):
        raise ValueError("Вектор запиту містить нескінченні або NaN значення")
    doc_norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query)
    if not np.all(doc_norms > 0):
        raise ValueError("Знайдено нульову норму серед локальних ембеддингів — ділення на нуль неможливе")
    if not (query_norm > 0):
        raise ValueError("Норма вектора запиту дорівнює нулю — ділення на нуль неможливе")
    # Точне повне обчислення по всіх 10 000 векторах без наближень: dot — один
    # матрично-векторний добуток, cosine — той самий dot, поділений на добуток норм,
    # L2 — евклідова відстань кожного документа до запиту.
    dot = embeddings @ query
    cosine = dot / (doc_norms * query_norm)
    l2 = np.linalg.norm(embeddings - query, axis=1)
    return {"cosine": cosine, "dot": dot, "l2": l2}


def validate_local_scores(cosine: np.ndarray, dot: np.ndarray, l2: np.ndarray) -> None:
    """Перевіряє скінченність і допустимі діапазони значень для всіх трьох локальних метрик."""
    for name, arr in (("cosine", cosine), ("dot", dot), ("l2", l2)):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Локальний масив {name} містить нескінченні або NaN значення")
    if not np.all((cosine >= -1.0001) & (cosine <= 1.0001)):
        raise RuntimeError("Локальні значення cosine виходять за межі допустимого діапазону [-1, 1]")
    if not np.all(l2 >= -1e-6):
        raise RuntimeError("Локальні значення L2 від'ємні, що неможливо для евклідової відстані")


def top5_indices_desc(scores: np.ndarray) -> np.ndarray:
    """Стабільне сортування за спаданням (для cosine і dot: більше — краще)."""
    return np.argsort(-scores, kind="stable")[:5]


def top5_indices_asc(scores: np.ndarray) -> np.ndarray:
    """Стабільне сортування за зростанням (для L2: менше — краще)."""
    return np.argsort(scores, kind="stable")[:5]


def check_ranking_invariants(cosine_idx: np.ndarray, dot_idx: np.ndarray, l2_idx: np.ndarray) -> tuple:
    """Для нормалізованих векторів топ-5 за cosine, dot і L2 мають збігатися порядково — це інваріант, а не спостереження."""
    cosine_dot_equal = bool(np.array_equal(cosine_idx, dot_idx))
    cosine_l2_equal = bool(np.array_equal(cosine_idx, l2_idx))
    if not cosine_dot_equal:
        raise RuntimeError(
            "Порушення інваріанту: топ-5 за cosine і dot product не збігаються порядково "
            "для нормалізованих векторів"
        )
    if not cosine_l2_equal:
        raise RuntimeError(
            "Порушення інваріанту: топ-5 за L2 не збігається порядково з топ-5 за cosine "
            "для нормалізованих векторів"
        )
    return cosine_dot_equal, cosine_l2_equal


def check_metric_relations(cosine: np.ndarray, dot: np.ndarray, l2: np.ndarray) -> tuple:
    """Перевіряє математичні співвідношення метрик на повному масиві з допуском для float32 (лише для валідації, не для ранжування)."""
    cosine_dot_residual = float(np.max(np.abs(cosine - dot)))
    l2_relation_residual = float(np.max(np.abs(l2 ** 2 - (2 - 2 * dot))))
    if cosine_dot_residual > METRIC_TOLERANCE:
        raise RuntimeError(
            f"Розбіжність cosine і dot product перевищує допуск {METRIC_TOLERANCE:.0e}: {cosine_dot_residual}"
        )
    if l2_relation_residual > METRIC_TOLERANCE:
        raise RuntimeError(
            f"Розбіжність L2² і (2 - 2·dot) перевищує допуск {METRIC_TOLERANCE:.0e}: {l2_relation_residual}"
        )
    return cosine_dot_residual, l2_relation_residual


def format_local_result(rank: int, row_idx: int, score: float, df: pd.DataFrame) -> str:
    """Формує один рядок локального результату: ранг, стабільний id рядка, значення метрики, назва, категорія, рік."""
    row = df.iloc[row_idx]
    return (
        f"{rank}. paper_{row_idx} | {score:.4f} | {row['title']} | "
        f"{row['category']} | {int(row['year'])}"
    )


def print_local_top5(title: str, indices: np.ndarray, scores: np.ndarray, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    for rank, idx in enumerate(indices, start=1):
        print(format_local_result(rank, int(idx), float(scores[idx]), df))


def run_local_metric_comparison(df: pd.DataFrame, model) -> np.ndarray:
    """Повне локальне порівняння cosine/dot/L2 на всіх 10 000 ембеддингах для PURE_QUERY."""
    print(f"\n=== Локальне порівняння метрик (cosine vs dot vs L2) для запиту: \"{PURE_QUERY}\" ===")
    embeddings = load_all_embeddings(df)
    query = encode_query(model, PURE_QUERY)
    metrics = compute_local_metrics(embeddings, query)
    validate_local_scores(metrics["cosine"], metrics["dot"], metrics["l2"])

    cosine_idx = top5_indices_desc(metrics["cosine"])
    dot_idx = top5_indices_desc(metrics["dot"])
    l2_idx = top5_indices_asc(metrics["l2"])

    cosine_dot_equal, cosine_l2_equal = check_ranking_invariants(cosine_idx, dot_idx, l2_idx)
    cosine_dot_residual, l2_relation_residual = check_metric_relations(
        metrics["cosine"], metrics["dot"], metrics["l2"]
    )

    print_local_top5("Локальний топ-5 за cosine similarity (більше — краще)", cosine_idx, metrics["cosine"], df)
    print_local_top5("Локальний топ-5 за dot product (більше — краще)", dot_idx, metrics["dot"], df)
    print_local_top5("Локальний топ-5 за L2 distance (менше — краще)", l2_idx, metrics["l2"], df)

    print(
        f"\nІнваріант: топ-5 cosine і dot product збігаються порядково: {cosine_dot_equal}; "
        f"топ-5 cosine і L2 збігаються порядково: {cosine_l2_equal}"
    )
    print(
        f"Максимальна розбіжність cosine vs dot на всьому масиві (10000 записів): "
        f"{cosine_dot_residual:.2e} (допуск {METRIC_TOLERANCE:.0e})"
    )
    print(
        f"Максимальна розбіжність L2² vs (2 - 2·dot) на всьому масиві (10000 записів): "
        f"{l2_relation_residual:.2e} (допуск {METRIC_TOLERANCE:.0e})"
    )
    return cosine_idx


def compare_pinecone_and_local_ids(pinecone_matches: list, local_cosine_indices: np.ndarray) -> dict:
    """Порівнює id топ-5 Pinecone з локальними cosine id; повертає лише фактичний результат (ordered_equal, overlap_count) без причинного висновку про джерело розбіжності."""
    pinecone_ids = [match.id for match in pinecone_matches]
    local_ids = [f"paper_{int(idx)}" for idx in local_cosine_indices]
    ordered_equal = pinecone_ids == local_ids
    overlap_count = len(set(pinecone_ids) & set(local_ids))
    return {
        "pinecone_ids": pinecone_ids,
        "local_ids": local_ids,
        "ordered_equal": ordered_equal,
        "overlap_count": overlap_count,
    }


def print_id_comparison(comparison: dict) -> None:
    print("\n=== Порівняння id: Pinecone топ-5 vs локальний cosine топ-5 ===")
    print(f"Pinecone: {comparison['pinecone_ids']}")
    print(f"Локально: {comparison['local_ids']}")
    print(f"Порядок збігається: {comparison['ordered_equal']}")
    print(f"Перетин (кількість спільних id): {comparison['overlap_count']} з 5")
    print(
        "Примітка: документація Pinecone описує індексацію щільних векторів як наближений (ANN) "
        "пошук, тому спостережена розбіжність узгоджується з наближеним пошуком. "
        "Це одне порівняння не ізолює й не доводить точну причину розбіжності — можливі й інші, "
        "тут не виміряні фактори. Локальні математичні інваріанти (cosine/dot/L2) перевірені "
        "незалежно від цього порівняння і залишаються справедливими."
    )


def main() -> None:
    # Ключ Pinecone береться з .env; сам файл не комітиться (доданий у .gitignore).
    load_dotenv()
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)
    model = load_model()

    df = load_local_data()
    lookup = build_lookup(df)

    pure_matches = run_pure_semantic(index, model, lookup)
    run_filter_a_literal(index, model, df, lookup)
    run_filter_a_supplementary(index, model, df, lookup)
    run_filter_b(index, model, lookup)

    local_cosine_indices = run_local_metric_comparison(df, model)
    comparison = compare_pinecone_and_local_ids(pure_matches, local_cosine_indices)
    print_id_comparison(comparison)


if __name__ == "__main__":
    main()
