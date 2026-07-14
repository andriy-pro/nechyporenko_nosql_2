import math
import os
import re

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Частина 5: гібридний пошук. BM25 шукає за точними токенами локально, векторний пошук —
# за змістом у вже заповненому індексі Pinecone, а RRF об'єднує два ранжування в одне.
INPUT_PARQUET = "data/arxiv_subset.parquet"
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
# З кожного джерела беремо топ-10, а показуємо топ-5: так у гібридний топ-5 може
# піднятися документ із «глибини» одного зі списків, якого не видно в жодному
# з показаних окремих топ-5.
SOURCE_TOP_K = 10
OUTPUT_TOP_K = 5
# k у формулі 1/(k + rank) пом'якшує різницю між сусідніми рангами: великий k (60)
# більше цінує присутність документа в обох списках, малий k (1) різко винагороджує
# перші місця кожного окремого списку.
RRF_K = 60
RRF_K_COMPARISON = 1
EXPECTED_ROW_COUNT = 10_000
METRIC = "cosine"
CLOUD = "aws"
REGION = "us-east-1"

TOKEN_RE = re.compile(r"[a-z0-9]+")
ROW_ID_RE = re.compile(r"^paper_(\d+)$")

QUERY_BERT = "BERT fine-tuning"
QUERY_LECUN = "Yann LeCun convolutional networks"
QUERY_EMOTIONS = "making computers understand human emotions from text"
QUERIES = [QUERY_BERT, QUERY_LECUN, QUERY_EMOTIONS]


# ---------- локальні дані та стабільні id ----------


def load_local_data() -> pd.DataFrame:
    """Читає підготовлений parquet і перевіряє форму, схему та унікальність перед будь-яким пошуком."""
    df = pd.read_parquet(INPUT_PARQUET)
    if df.shape != (10_000, 6):
        raise RuntimeError(f"Очікується форма (10000, 6), отримано {df.shape}")
    expected_columns = ["id", "title", "abstract", "authors", "year", "category"]
    if list(df.columns) != expected_columns:
        raise RuntimeError(f"Очікується порядок колонок {expected_columns}, отримано {list(df.columns)}")
    if not df["id"].is_unique:
        raise RuntimeError("Значення id не унікальні")
    for column in ("id", "title", "abstract"):
        if df[column].isna().any():
            raise RuntimeError(f"Знайдено порожнє (null) значення у колонці {column}")
        if (df[column].astype(str).str.strip().str.len() == 0).any():
            raise RuntimeError(f"Знайдено порожній (лише пробіли) рядок у колонці {column}")
    return df.reset_index(drop=True)


def row_id(row: int) -> str:
    """Стабільне відображення номера рядка на id основного індексу: рядок i -> paper_i."""
    return f"paper_{row}"


def parse_row_id(item_id: str, row_count: int) -> int:
    """Розбирає id формату paper_<row> назад у номер рядка; відхиляє некоректний формат,
    рядок поза межами [0, row_count), і будь-яке неканонічне написання (наприклад, "paper_00" —
    round-trip row_id(row) == item_id має точно відновити оригінальний рядок)."""
    match = ROW_ID_RE.fullmatch(item_id)
    if not match:
        raise RuntimeError(f"Некоректний формат id: {item_id!r}")
    row = int(match.group(1))
    if not (0 <= row < row_count):
        raise RuntimeError(f"Рядок {row} з id {item_id!r} поза межами [0, {row_count})")
    if row_id(row) != item_id:
        raise RuntimeError(f"Id {item_id!r} не є канонічним записом для рядка {row}")
    return row


def assert_top_output_alignment(results: list[dict], df: pd.DataFrame, output_top_k: int = OUTPUT_TOP_K) -> None:
    """Підтверджує, що перші OUTPUT_TOP_K id/скорів справді узгоджені з локальними рядками джерела."""
    for item in results[:output_top_k]:
        row = item["row"]
        if row_id(row) != item["id"]:
            raise RuntimeError(f"Id {item['id']!r} не узгоджений з номером рядка {row}")
        if not (0 <= row < len(df)):
            raise RuntimeError(f"Рядок {row} для id {item['id']!r} поза межами локального датафрейму")


# ---------- точний за токенами BM25 ----------


def tokenize(text: str) -> list[str]:
    """Детермінований токенізатор: лише алфанумеричні токени в нижньому регістрі. Дефіс не
    входить до токена (наприклад, "self-supervised" -> ["self", "supervised"]), що заразом
    виключає підрядкові збіги на кшталт "bert" усередині "Albert"/"Robert"."""
    return TOKEN_RE.findall(text.lower())


def build_bm25_corpus(df: pd.DataFrame) -> list[list[str]]:
    """Токенізує заголовок+анотацію кожного документа один раз — основа і для BM25, і для частот токенів."""
    return [tokenize(f"{row.title} {row.abstract}") for row in df.itertuples()]


def build_bm25_index(corpus_tokens: list[list[str]]) -> BM25Okapi:
    return BM25Okapi(corpus_tokens)


def measure_query_token_frequencies(corpus_tokens: list[list[str]], query: str) -> dict[str, int]:
    """Точна кількість документів, що містять кожен токен запиту (повний токен, без підрядкового збігу)."""
    tokens = tokenize(query)
    doc_token_sets = [set(doc) for doc in corpus_tokens]
    return {token: sum(1 for doc_tokens in doc_token_sets if token in doc_tokens) for token in tokens}


def top_k_indices_desc(scores: np.ndarray, top_k: int) -> np.ndarray:
    """Стабільне сортування за спаданням: рівні скори лишаються у порядку зростання позиції рядка."""
    return np.argsort(-scores, kind="stable")[:top_k]


def bm25_full_scores(bm25: BM25Okapi, query: str, row_count: int) -> np.ndarray:
    """Обчислює BM25-скор для кожного документа корпусу і перевіряє довжину/скінченність/наявність
    хоча б одного додатного скору до будь-якого відбору топ-K — порожня релевантність не вигадується."""
    tokens = tokenize(query)
    scores = np.asarray(bm25.get_scores(tokens), dtype=np.float64)
    if scores.shape[0] != row_count:
        raise RuntimeError(
            f"Довжина масиву BM25-скорів {scores.shape[0]} не відповідає кількості документів {row_count}"
        )
    if not np.all(np.isfinite(scores)):
        raise RuntimeError(f"BM25-скори для запиту {query!r} містять нескінченні або NaN значення")
    if not np.any(scores > 0):
        raise RuntimeError(f"Жодного додатного BM25-скору для запиту {query!r}")
    return scores


def bm25_top_k(scores: np.ndarray, top_k: int = SOURCE_TOP_K) -> list[dict]:
    """Відбирає точно top_k результатів: спадання BM25-скору, за рівності — зростання позиції рядка."""
    indices = top_k_indices_desc(scores, top_k)
    return [{"id": row_id(int(idx)), "row": int(idx), "score": float(scores[idx])} for idx in indices]


# ---------- векторний адаптер (Pinecone, лише читання) ----------


def load_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def encode_query_vector(model: SentenceTransformer, text: str) -> list:
    """Кодує запит у нормалізований вектор і перевіряє його коректність до відправлення в Pinecone."""
    embedding = model.encode([text], normalize_embeddings=True)[0]
    embedding = np.asarray(embedding)
    if embedding.shape != (VECTOR_DIM,):
        raise ValueError(f"Очікується розмірність ({VECTOR_DIM},), отримано {embedding.shape}")
    if not np.all(np.isfinite(embedding)):
        raise ValueError("Вектор запиту містить нескінченні або NaN значення")
    norm = float(np.linalg.norm(embedding))
    if not (0.999 <= norm <= 1.001):
        raise ValueError(f"Норма вектора запиту поза межами [0.999, 1.001]: {norm}")
    return embedding.tolist()


def vector_query(index, vector: list, top_k: int = SOURCE_TOP_K) -> list:
    """Один запит до дефолтного namespace без фільтра, з метаданими і без значень векторів."""
    response = index.query(vector=vector, top_k=top_k, include_metadata=True, include_values=False)
    return response.matches


def validate_vector_matches(matches: list, df: pd.DataFrame) -> list[dict]:
    """Вимагає рівно SOURCE_TOP_K унікальних результатів формату paper_<row>, рядки в межах,
    скінченні score у діапазоні косинусної схожості, спадний порядок, і arxiv_id хмари, що
    точно збігається з локальним parquet-id того самого рядка (перевірка на джерельну розбіжність)."""
    if len(matches) != SOURCE_TOP_K:
        raise RuntimeError(f"Очікувалось {SOURCE_TOP_K} векторних результатів, отримано {len(matches)}")
    row_count = len(df)
    seen_ids: set[str] = set()
    results: list[dict] = []
    previous_score = None
    for match in matches:
        if match.id in seen_ids:
            raise RuntimeError(f"Дублікат id у векторних результатах: {match.id}")
        seen_ids.add(match.id)
        row = parse_row_id(match.id, row_count)
        score = float(match.score)
        if not math.isfinite(score):
            raise RuntimeError(f"Нескінченний або NaN score для {match.id}")
        if not (-1.0001 <= score <= 1.0001):
            raise RuntimeError(f"Score поза межами косинусної схожості для {match.id}: {score}")
        if previous_score is not None and score > previous_score:
            raise RuntimeError("Векторні результати не впорядковані за спаданням score")
        previous_score = score
        meta = match.metadata or {}
        cloud_arxiv_id = meta.get("arxiv_id")
        local_id = str(df.iloc[row]["id"])
        if cloud_arxiv_id != local_id:
            raise RuntimeError(
                f"arxiv_id хмари {cloud_arxiv_id!r} не збігається з локальним id {local_id!r} для рядка {row}"
            )
        results.append({"id": match.id, "row": row, "score": score})
    if len(results) != SOURCE_TOP_K:
        raise RuntimeError("Кількість перевірених векторних результатів не збігається з очікуваною")
    return results


def get_validated_index(pc):
    """Read-only перевірка, що arxiv-papers існує, готовий, з очікуваною конфігурацією і
    рівно EXPECTED_ROW_COUNT векторів. Жодного create/upsert/update/delete виклику в цьому скрипті."""
    existing_names = [idx["name"] for idx in pc.list_indexes()]
    if INDEX_NAME not in existing_names:
        raise RuntimeError(f"Індекс {INDEX_NAME} відсутній — гібридний пошук вимагає вже заповненого основного індексу")
    desc = pc.describe_index(INDEX_NAME)
    config_ok = (
        desc.status.ready is True
        and desc.dimension == VECTOR_DIM
        and desc.metric == METRIC
        and desc.spec.serverless.cloud == CLOUD
        and desc.spec.serverless.region == REGION
    )
    if not config_ok:
        raise RuntimeError(f"Конфігурація індексу {INDEX_NAME} не відповідає очікуваній")
    index = pc.Index(INDEX_NAME)
    stats = index.describe_index_stats()
    namespaces = stats.namespaces or {}
    if set(namespaces.keys()) != {""}:
        raise RuntimeError(f"Індекс {INDEX_NAME} містить неочікуваний набір namespace (потрібен лише дефолтний)")
    count = namespaces[""].vector_count
    if count != EXPECTED_ROW_COUNT:
        raise RuntimeError(f"Індекс {INDEX_NAME} містить {count} векторів замість очікуваних {EXPECTED_ROW_COUNT}")
    return index


# ---------- Reciprocal Rank Fusion ----------


def rank_map_from_ordered_ids(ordered_ids: list[str]) -> dict[str, int]:
    """Будує 1-based ранг за позицією у впорядкованому списку; відхиляє порожній список і дублікати."""
    if not ordered_ids:
        raise RuntimeError("Порожній впорядкований список id для RRF")
    rank_map: dict[str, int] = {}
    for rank, item_id in enumerate(ordered_ids, start=1):
        if item_id in rank_map:
            raise RuntimeError(f"Дублікат id {item_id!r} у джерельному списку для RRF")
        rank_map[item_id] = rank
    return rank_map


# RRF свідомо працює лише з позиціями (рангами), а не з самими скорами: бали BM25 і
# cosine-значення мають різні шкали, тож їх пряме додавання порівнювало б непорівнюване.
def fuse_rrf(bm25_ids: list[str], vector_ids: list[str], k: int, row_count: int) -> list[dict]:
    """Reciprocal Rank Fusion: RRF(d) = сума 1/(k + rank_i(d)) за списками, де документ присутній;
    документ, відсутній в одному зі списків, дає нуль для цього списку. Порядок виводу —
    спадання повноточного RRF-скору, за рівності — зростання номера рядка (не округленого
    відображуваного скору, а самого id)."""
    if k <= 0:
        raise RuntimeError(f"k має бути додатним, отримано {k}")
    bm25_rank = rank_map_from_ordered_ids(bm25_ids)
    vector_rank = rank_map_from_ordered_ids(vector_ids)
    union_ids = set(bm25_rank) | set(vector_rank)
    fused = []
    for item_id in union_ids:
        row = parse_row_id(item_id, row_count)
        bm25_source_rank = bm25_rank.get(item_id)
        vector_source_rank = vector_rank.get(item_id)
        score = 0.0
        if bm25_source_rank is not None:
            score += 1.0 / (k + bm25_source_rank)
        if vector_source_rank is not None:
            score += 1.0 / (k + vector_source_rank)
        fused.append(
            {
                "id": item_id,
                "row": row,
                "score": score,
                "bm25_rank": bm25_source_rank,
                "vector_rank": vector_source_rank,
            }
        )
    fused.sort(key=lambda item: (-item["score"], item["row"]))
    return fused


def verify_rrf_scores(fused: list[dict], bm25_ids: list[str], vector_ids: list[str], k: int, row_count: int) -> None:
    """Незалежно перевіряє повний об'єднаний список fuse_rrf до будь-якого форматування чи друку:
    унікальність id і точну відповідність об'єднанню обох джерельних списків, канонічну
    відповідність id/row, точні bm25_rank/vector_rank з незалежно побудованих карт рангів,
    повноточний перерахунок score за формулою, і точний детермінований порядок (спадання score,
    за рівності — зростання row)."""
    bm25_rank = rank_map_from_ordered_ids(bm25_ids)
    vector_rank = rank_map_from_ordered_ids(vector_ids)
    expected_union = set(bm25_rank) | set(vector_rank)

    seen_ids: set[str] = set()
    for item in fused:
        if item["id"] in seen_ids:
            raise RuntimeError(f"Дублікат id {item['id']!r} у об'єднаному RRF-списку")
        seen_ids.add(item["id"])

    if seen_ids != expected_union:
        raise RuntimeError("Об'єднаний RRF-список не дорівнює точно об'єднанню обох джерельних списків")

    for item in fused:
        expected_row = parse_row_id(item["id"], row_count)
        if item["row"] != expected_row:
            raise RuntimeError(f"Поле row для {item['id']!r} не відповідає канонічному id")

        expected_bm25_rank = bm25_rank.get(item["id"])
        expected_vector_rank = vector_rank.get(item["id"])
        if item["bm25_rank"] != expected_bm25_rank:
            raise RuntimeError(f"bm25_rank для {item['id']!r} не збігається з незалежною картою рангів")
        if item["vector_rank"] != expected_vector_rank:
            raise RuntimeError(f"vector_rank для {item['id']!r} не збігається з незалежною картою рангів")

        expected_score = 0.0
        if expected_bm25_rank is not None:
            expected_score += 1.0 / (k + expected_bm25_rank)
        if expected_vector_rank is not None:
            expected_score += 1.0 / (k + expected_vector_rank)
        if not math.isclose(expected_score, item["score"], rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError(f"RRF-скор для {item['id']!r} не збігається з незалежним перерахунком")

    expected_order = sorted(fused, key=lambda item: (-item["score"], item["row"]))
    if [item["id"] for item in fused] != [item["id"] for item in expected_order]:
        raise RuntimeError("Об'єднаний RRF-список не впорядкований за спаданням score, потім зростанням row")


# ---------- форматування виводу ----------


def _fragment(text: str, max_chars: int = 160) -> str:
    normalized = re.sub(r"\s+", " ", str(text)).strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rstrip() + "…"


def format_bm25_result(rank: int, item: dict, df: pd.DataFrame) -> str:
    row = df.iloc[item["row"]]
    return (
        f"{rank}. {item['id']} | BM25={item['score']:.4f} | {row['title']} | "
        f"{row['category']} | {int(row['year'])} | {_fragment(row['abstract'])}"
    )


def format_vector_result(rank: int, item: dict, df: pd.DataFrame) -> str:
    row = df.iloc[item["row"]]
    return (
        f"{rank}. {item['id']} | cosine={item['score']:.4f} | {row['title']} | "
        f"{row['category']} | {int(row['year'])} | {_fragment(row['abstract'])}"
    )


def format_rrf_result(rank: int, item: dict, df: pd.DataFrame) -> str:
    row = df.iloc[item["row"]]
    bm25_rank_display = item["bm25_rank"] if item["bm25_rank"] is not None else "—"
    vector_rank_display = item["vector_rank"] if item["vector_rank"] is not None else "—"
    return (
        f"{rank}. {item['id']} | RRF={item['score']:.6f} | bm25_rank={bm25_rank_display} | "
        f"vector_rank={vector_rank_display} | {row['title']} | {row['category']} | "
        f"{int(row['year'])} | {_fragment(row['abstract'])}"
    )


def print_bm25_top(query: str, results: list[dict], df: pd.DataFrame) -> None:
    print(f"\n=== BM25 топ-5: \"{query}\" ===")
    for rank, item in enumerate(results[:OUTPUT_TOP_K], start=1):
        print(format_bm25_result(rank, item, df))


def print_vector_top(query: str, results: list[dict], df: pd.DataFrame) -> None:
    print(f"\n=== Векторний топ-5: \"{query}\" ===")
    for rank, item in enumerate(results[:OUTPUT_TOP_K], start=1):
        print(format_vector_result(rank, item, df))


def print_rrf_top(label: str, query: str, fused: list[dict], df: pd.DataFrame) -> None:
    print(f"\n=== {label}: \"{query}\" ===")
    for rank, item in enumerate(fused[:OUTPUT_TOP_K], start=1):
        print(format_rrf_result(rank, item, df))


def main() -> None:
    # Локальні дані і повний BM25-прохід по всіх трьох запитах повинні завершитися й
    # пройти перевірку до завантаження моделі, а модель — до load_dotenv()/Pinecone(...):
    # пошкоджений локальний вхід не повинен спричиняти споживання облікових даних чи хмари.
    df = load_local_data()
    row_count = len(df)

    corpus_tokens = build_bm25_corpus(df)
    bm25 = build_bm25_index(corpus_tokens)

    bm25_by_query: dict[str, list[dict]] = {}
    for query in QUERIES:
        frequencies = measure_query_token_frequencies(corpus_tokens, query)
        print(f"Токени запиту {query!r}: частоти документів {frequencies}")
        scores = bm25_full_scores(bm25, query, row_count)
        results = bm25_top_k(scores)
        assert_top_output_alignment(results, df)
        bm25_by_query[query] = results

    model = load_model()

    load_dotenv()
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = get_validated_index(pc)

    for query in QUERIES:
        bm25_results = bm25_by_query[query]

        vector = encode_query_vector(model, query)
        matches = vector_query(index, vector)
        vector_results = validate_vector_matches(matches, df)
        assert_top_output_alignment(vector_results, df)

        bm25_ids = [item["id"] for item in bm25_results]
        vector_ids = [item["id"] for item in vector_results]

        # Для k=60 і k=1 беруться ті самі два джерельні списки — порівнюється лише формула
        # злиття, тому додаткові запити до BM25 чи Pinecone не потрібні.
        fused_main = fuse_rrf(bm25_ids, vector_ids, RRF_K, row_count)
        verify_rrf_scores(fused_main, bm25_ids, vector_ids, RRF_K, row_count)
        fused_comparison = fuse_rrf(bm25_ids, vector_ids, RRF_K_COMPARISON, row_count)
        verify_rrf_scores(fused_comparison, bm25_ids, vector_ids, RRF_K_COMPARISON, row_count)

        print_bm25_top(query, bm25_results, df)
        print_vector_top(query, vector_results, df)
        print_rrf_top(f"Гібридний RRF топ-5 (k={RRF_K})", query, fused_main, df)
        print_rrf_top(f"Порівняння RRF k={RRF_K_COMPARISON}", query, fused_comparison, df)


if __name__ == "__main__":
    main()
