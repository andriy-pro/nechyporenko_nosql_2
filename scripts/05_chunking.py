import json
import math
import numbers
import os
import re
import time
from collections.abc import Mapping

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Частина 4: порівнюємо дві стратегії розбиття довгих анотацій на чанки. Кожна стратегія
# отримує окремий індекс Pinecone, щоб пошук по них можна було зіставляти напряму на
# однакових запитах.
INPUT_PARQUET = "data/arxiv_subset.parquet"
MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
TOP_N_ARTICLES = 30
FIXED_CHUNK_WORDS = 150
FIXED_OVERLAP_WORDS = 30
FIXED_STEP_WORDS = FIXED_CHUNK_WORDS - FIXED_OVERLAP_WORDS
SEMANTIC_MAX_WORDS = 150
EMBED_BATCH_SIZE = 64
UPSERT_BATCH_SIZE = 100
TOP_K = 5
FIXED_INDEX_NAME = "arxiv-chunks-fixed"
SEMANTIC_INDEX_NAME = "arxiv-chunks-semantic"
POLL_INTERVAL_SECONDS = 5
FINAL_COUNT_POLL_TIMEOUT_SECONDS = 4200
READY_POLL_TIMEOUT_SECONDS = 120
READY_POLL_INTERVAL_SECONDS = 2
METRIC = "cosine"
CLOUD = "aws"
REGION = "us-east-1"
# Один upsert-запит Pinecone обмежений 2 MB, тому розмір кожного майбутнього батча
# оцінюється заздалегідь, ще до будь-якого реального виклику.
MAX_PAYLOAD_BYTES = 2_000_000
EXPECTED_FIXED_CHUNK_COUNT = 90
EXPECTED_SEMANTIC_CHUNK_COUNT = 90
REQUIRED_METADATA_KEYS = {"arxiv_id", "title", "chunk_text", "chunk_num", "year", "category"}

# Межа речення — розділовий знак (. ! ?) з наступним пробілом: простого правила
# достатньо для англомовних анотацій arXiv без окремого NLP-інструмента.
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

QUERY_GRB = "gamma-ray burst afterglows and high-energy emission"
QUERY_DARK_MATTER = "dark matter distribution in galaxies and clusters"
QUERY_EXOPLANETS = "detection and formation of extrasolar planets"
QUERIES = [QUERY_GRB, QUERY_DARK_MATTER, QUERY_EXOPLANETS]


# ---------- локальні дані та відбір статей ----------


def load_local_data() -> pd.DataFrame:
    """Читає підготовлений parquet і перевіряє форму, схему та унікальність перед будь-яким чанкінгом."""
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


def word_count(text: str) -> int:
    return len(str(text).split())


def select_longest_articles(df: pd.DataFrame, top_n: int = TOP_N_ARTICLES) -> pd.DataFrame:
    """Детерміновано відбирає top_n найдовших анотацій: спадання за кількістю слів,
    зростання за вихідною позицією рядка як тайбрейк — без перемішування."""
    working = df.copy()
    working["orig_pos"] = working.index
    working["abstract_word_count"] = working["abstract"].apply(word_count)
    selected = working.sort_values(
        by=["abstract_word_count", "orig_pos"],
        ascending=[False, True],
        kind="stable",
    ).head(top_n)
    return selected.reset_index(drop=True)


# ---------- нормалізація тексту та розбиття на речення ----------


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def split_sentences(text: str) -> list[str]:
    normalized = str(text).strip()
    pieces = SENTENCE_SPLIT_RE.split(normalized)
    return [p for p in pieces if p]


# ---------- чанкер фіксованого розміру ----------


def build_fixed_chunks(
    words: list[str],
    window: int = FIXED_CHUNK_WORDS,
    step: int = FIXED_STEP_WORDS,
) -> list[list[str]]:
    """Ковзне вікно words з overlap = window - step. Кожен непорожній нефінальний
    чанк має рівно window слів; наступний чанк завжди починається рівно на step
    слів пізніше, тому перекриття з попереднім чанком завжди дорівнює window - step."""
    if window <= 0 or step <= 0 or step > window:
        raise ValueError("Некоректні параметри вікна/кроку фіксованого чанкера")
    n = len(words)
    if n == 0:
        return []
    chunks: list[list[str]] = []
    i = 0
    while True:
        chunk = words[i : i + window]
        if not chunk:
            break
        chunks.append(chunk)
        if i + window >= n:
            break
        i += step
    return chunks


def fixed_internal_boundaries(
    n_words: int,
    window: int = FIXED_CHUNK_WORDS,
    step: int = FIXED_STEP_WORDS,
) -> list[int]:
    """Позиції (у словах), з яких починається кожен чанк, окрім першого — для аналізу перетину з реченнями."""
    if n_words == 0:
        return []
    boundaries = []
    i = 0
    while True:
        if i > 0:
            boundaries.append(i)
        chunk = min(window, n_words - i)
        if chunk <= 0:
            break
        if i + window >= n_words:
            break
        i += step
    return boundaries


def validate_fixed_coverage(
    words: list[str],
    chunks: list[list[str]],
    overlap: int = FIXED_OVERLAP_WORDS,
) -> None:
    """Перевіряє, що конкатенація чанків (перший повністю, кожен наступний — без
    перших overlap слів) точно відтворює вихідну послідовність слів."""
    if not chunks:
        if words:
            raise RuntimeError("Немає чанків для непорожнього тексту")
        return
    reconstructed = list(chunks[0])
    for chunk in chunks[1:]:
        reconstructed.extend(chunk[overlap:])
    if reconstructed != words:
        raise RuntimeError("Фіксовані чанки не покривають точно вихідний текст з урахуванням перекриття")


# ---------- семантичний чанкер ----------


# «Семантичним» цей чанкер названо тому, що він поважає межі речень як межі думки;
# жодної схожості між реченнями він не обчислює — це жадібне пакування цілих речень
# до ліміту слів.
def build_semantic_chunks(sentences: list[str], max_words: int = SEMANTIC_MAX_WORDS) -> list[str]:
    """Жадібно пакує цілі речення в чанк, поки сумарна кількість слів <= max_words;
    перед реченням, що перевищило б ліміт, починає новий чанк. Жодне речення не розрізається."""
    chunks: list[str] = []
    current_sentences: list[str] = []
    current_wc = 0
    for sentence in sentences:
        sentence_wc = word_count(sentence)
        if sentence_wc > max_words:
            raise RuntimeError(
                f"Речення довжиною {sentence_wc} слів перевищує ліміт {max_words} — розбиття речення заборонене"
            )
        if current_sentences and current_wc + sentence_wc > max_words:
            chunks.append(" ".join(current_sentences))
            current_sentences = []
            current_wc = 0
        current_sentences.append(sentence)
        current_wc += sentence_wc
    if current_sentences:
        chunks.append(" ".join(current_sentences))
    return chunks


def validate_semantic_coverage(sentences: list[str], chunks: list[str]) -> None:
    """Перевіряє, що злиті слова всіх чанків точно відповідають словам усіх речень — без пропусків і повторів."""
    original_words: list[str] = []
    for sentence in sentences:
        original_words.extend(sentence.split())
    chunk_words: list[str] = []
    for chunk in chunks:
        chunk_words.extend(chunk.split())
    if chunk_words != original_words:
        raise RuntimeError("Семантичні чанки не покривають точно всі слова речень без пропусків/повторів")


# ---------- побудова записів для обох стратегій ----------


def make_chunk_records(selected_df: pd.DataFrame, strategy: str, chunk_builder) -> list[dict]:
    records = []
    for _, row in selected_df.iterrows():
        row_pos = int(row["orig_pos"])
        chunk_texts = chunk_builder(row)
        for chunk_num, chunk_text in enumerate(chunk_texts):
            records.append(
                {
                    # Id чанка кодує стратегію, вихідний рядок статті та номер чанка —
                    # цього достатньо, щоб однозначно відновити походження результату пошуку.
                    "chunk_id": f"{strategy}_paper_{row_pos}_chunk_{chunk_num}",
                    "arxiv_id": str(row["id"]),
                    "title": str(row["title"]),
                    "chunk_text": chunk_text,
                    "chunk_num": chunk_num,
                    "year": int(row["year"]),
                    "category": str(row["category"]),
                }
            )
    return records


def generate_fixed_records(selected_df: pd.DataFrame) -> list[dict]:
    def builder(row):
        normalized = normalize_whitespace(row["abstract"])
        words = normalized.split()
        chunks = build_fixed_chunks(words)
        validate_fixed_coverage(words, chunks)
        return [" ".join(chunk) for chunk in chunks]

    return make_chunk_records(selected_df, "fixed", builder)


def generate_semantic_records(selected_df: pd.DataFrame) -> list[dict]:
    def builder(row):
        normalized = normalize_whitespace(row["abstract"])
        sentences = split_sentences(normalized)
        chunks = build_semantic_chunks(sentences)
        validate_semantic_coverage(sentences, chunks)
        return chunks

    return make_chunk_records(selected_df, "semantic", builder)


def assert_exact_chunk_counts(fixed_records: list[dict], semantic_records: list[dict]) -> None:
    """Зупиняє виконання до будь-якої роботи з моделлю/клієнтом, якщо кількість
    чанків відхилилась від прийнятих 90+90 — регресія не повинна мовчки створити
    індекс іншого розміру."""
    if len(fixed_records) != EXPECTED_FIXED_CHUNK_COUNT:
        raise RuntimeError(
            f"Очікувалось рівно {EXPECTED_FIXED_CHUNK_COUNT} фіксованих чанків, отримано {len(fixed_records)}"
        )
    if len(semantic_records) != EXPECTED_SEMANTIC_CHUNK_COUNT:
        raise RuntimeError(
            f"Очікувалось рівно {EXPECTED_SEMANTIC_CHUNK_COUNT} семантичних чанків, отримано {len(semantic_records)}"
        )


def compute_boundary_stats(selected_df: pd.DataFrame) -> dict:
    """Зіставляє внутрішні межі фіксованих чанків із межами речень (без інтерпретації, лише факти)."""
    total_boundaries = 0
    aligned_with_sentence_end = 0
    for _, row in selected_df.iterrows():
        normalized = normalize_whitespace(row["abstract"])
        words = normalized.split()
        sentences = split_sentences(normalized)
        sentence_end_offsets = set()
        cursor = 0
        for sentence in sentences:
            cursor += word_count(sentence)
            sentence_end_offsets.add(cursor)
        boundaries = fixed_internal_boundaries(len(words))
        total_boundaries += len(boundaries)
        aligned_with_sentence_end += sum(1 for b in boundaries if b in sentence_end_offsets)
    return {
        "total_internal_boundaries": total_boundaries,
        "aligned_with_sentence_end": aligned_with_sentence_end,
        "inside_sentence": total_boundaries - aligned_with_sentence_end,
    }


# ---------- токенізаторна безпека та ембеддинги ----------


def load_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def combined_text(record: dict) -> str:
    return f"{record['title']} [SEP] {record['chunk_text']}"


def measure_token_counts(model: SentenceTransformer, records: list[dict]) -> list[int]:
    tokenizer = model.tokenizer
    counts = []
    for record in records:
        token_ids = tokenizer(combined_text(record), truncation=False, add_special_tokens=True)["input_ids"]
        counts.append(len(token_ids))
    return counts


def validate_token_lengths(model: SentenceTransformer, records: list[dict]) -> int:
    """Вимірює реальну довжину токенів кожного об'єднаного тексту і зупиняється,
    якщо будь-який вхід перевищив би max_seq_length моделі — без мовчазного обрізання."""
    max_seq_length = model.max_seq_length
    counts = measure_token_counts(model, records)
    max_count = max(counts) if counts else 0
    if max_count > max_seq_length:
        raise RuntimeError(
            f"Максимальна довжина токенів {max_count} перевищує max_seq_length моделі {max_seq_length}"
        )
    return max_count


def encode_records(model: SentenceTransformer, records: list[dict]) -> np.ndarray:
    texts = [combined_text(record) for record in records]
    embeddings = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.shape != (len(records), VECTOR_DIM):
        raise RuntimeError(f"Очікується форма ({len(records)}, {VECTOR_DIM}), отримано {embeddings.shape}")
    if not np.all(np.isfinite(embeddings)):
        raise RuntimeError("Ембеддинги чанків містять нескінченні або NaN значення")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.all((norms >= 0.999) & (norms <= 1.001)):
        raise RuntimeError("Норми ембеддингів чанків виходять за межі [0.999, 1.001]")
    return embeddings


def encode_query_vector(model: SentenceTransformer, text: str) -> list:
    embedding = model.encode([text], normalize_embeddings=True)[0]
    if embedding.shape[0] != VECTOR_DIM:
        raise ValueError(f"Очікується розмірність {VECTOR_DIM}, отримано {embedding.shape[0]}")
    if not np.all(np.isfinite(embedding)):
        raise ValueError("Вектор запиту містить нескінченні або NaN значення")
    norm = float(np.linalg.norm(embedding))
    if not (0.999 <= norm <= 1.001):
        raise ValueError(f"Норма вектора запиту поза межами [0.999, 1.001]: {norm}")
    return embedding.tolist()


# ---------- підготовка записів Pinecone і перевірка розміру батчів ----------


def prepare_pinecone_records(records: list[dict], embeddings: np.ndarray) -> list[dict]:
    """Перевіряє точну відповідність кількості/форми/скінченності/норм ембеддингів
    записам до будь-якого zip() — розбіжність довжини інакше мовчки обрізає дані."""
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or embeddings.shape[1] != VECTOR_DIM:
        raise RuntimeError(
            f"Очікується 2D-масив ембеддингів з розмірністю {VECTOR_DIM}, отримано форму {embeddings.shape}"
        )
    if embeddings.shape[0] != len(records):
        raise RuntimeError(
            f"Кількість записів {len(records)} не збігається з кількістю ембеддингів {embeddings.shape[0]}"
        )
    if not np.all(np.isfinite(embeddings)):
        raise RuntimeError("Ембеддинги містять нескінченні або NaN значення")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.all((norms >= 0.999) & (norms <= 1.001)):
        raise RuntimeError("Норми ембеддингів виходять за межі [0.999, 1.001]")

    prepared = []
    for record, vector in zip(records, embeddings):
        prepared.append(
            {
                "id": record["chunk_id"],
                "values": vector.tolist(),
                "metadata": {
                    "arxiv_id": record["arxiv_id"],
                    "title": record["title"],
                    "chunk_text": record["chunk_text"],
                    "chunk_num": record["chunk_num"],
                    "year": record["year"],
                    "category": record["category"],
                },
            }
        )
    return prepared


def validate_payload_sizes(prepared_records: list[dict], batch_size: int = UPSERT_BATCH_SIZE) -> list[int]:
    """Оцінює компактний JSON-розмір кожного майбутнього батча до будь-якого реального виклику upsert."""
    sizes = []
    for start in range(0, len(prepared_records), batch_size):
        batch = prepared_records[start : start + batch_size]
        payload = json.dumps(batch, separators=(",", ":"))
        size = len(payload.encode("utf-8"))
        if size >= MAX_PAYLOAD_BYTES:
            raise RuntimeError(f"Розмір батча, що починається з {start}: {size} байт перевищує ліміт {MAX_PAYLOAD_BYTES}")
        sizes.append(size)
    return sizes


# ---------- безпечна робота з індексами Pinecone (виконується лише після дозволу) ----------


def list_index_names(pc) -> list:
    return [idx["name"] for idx in pc.list_indexes()]


def wait_until_ready(pc, index_name: str, timeout_seconds: int = READY_POLL_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if pc.describe_index(index_name).status.ready:
            return
        time.sleep(READY_POLL_INTERVAL_SECONDS)
    raise TimeoutError(f"Індекс {index_name} не перейшов у стан ready за відведений час")


def validate_index_config(pc, index_name: str) -> None:
    """Перевіряє точну конфігурацію індексу; ніколи не звертається до host чи повного дескриптора."""
    desc = pc.describe_index(index_name)
    config_ok = (
        desc.status.ready is True
        and desc.dimension == VECTOR_DIM
        and desc.metric == METRIC
        and desc.spec.serverless.cloud == CLOUD
        and desc.spec.serverless.region == REGION
    )
    if not config_ok:
        raise RuntimeError(f"Конфігурація індексу {index_name} не відповідає очікуваній")


def get_default_namespace_count(index) -> int:
    stats = index.describe_index_stats()
    namespaces = stats.namespaces or {}
    if set(namespaces.keys()) - {""}:
        raise RuntimeError("Виявлено неочікувані namespace — очікується лише дефолтний")
    default_ns = namespaces.get("", None)
    return default_ns.vector_count if default_ns else 0


def upsert_prepared_records(index, prepared_records: list[dict], desc: str) -> int:
    verified_total = 0
    for start in tqdm(range(0, len(prepared_records), UPSERT_BATCH_SIZE), desc=desc):
        batch = prepared_records[start : start + UPSERT_BATCH_SIZE]
        response = index.upsert(vectors=batch)
        if response.upserted_count != len(batch):
            raise RuntimeError(
                f"Батч, що починається з позиції {start}: очікувалось {len(batch)} "
                f"підтверджених записів, отримано {response.upserted_count}"
            )
        verified_total += response.upserted_count
    return verified_total


def wait_for_final_count(
    index,
    expected_count: int,
    timeout_seconds: int = FINAL_COUNT_POLL_TIMEOUT_SECONDS,
) -> int:
    deadline = time.monotonic() + timeout_seconds
    count = get_default_namespace_count(index)
    while count != expected_count and time.monotonic() < deadline:
        time.sleep(POLL_INTERVAL_SECONDS)
        count = get_default_namespace_count(index)
    if count != expected_count:
        raise TimeoutError(
            f"Індекс не досяг очікуваної кількості {expected_count} за відведений час "
            f"(останнє спостережене значення: {count})"
        )
    return count


def _inspect_existing_target(pc, index_name: str, expected_count: int) -> int:
    """Read-only перевірка одного вже існуючого індексу: готовність, точна конфігурація,
    відсутність неочікуваних namespace, точна очікувана кількість. Жодного мутуючого виклику."""
    wait_until_ready(pc, index_name)
    validate_index_config(pc, index_name)
    index = pc.Index(index_name)
    count = get_default_namespace_count(index)
    if count != expected_count:
        raise RuntimeError(
            f"Індекс {index_name} вже існує, але містить {count} записів замість очікуваних "
            f"{expected_count}. Автоматичне довантаження або виправлення не виконується."
        )
    return count


def inspect_dual_targets(pc, fixed_expected_count: int, semantic_expected_count: int):
    """Один прохід read-only інспекції ОБОХ цільових індексів до будь-якої мутації.
    Повертає ("create_both", None) або ("reuse_both", {ім'я: кількість, ...}).
    Рівно один присутній індекс, часткова/надлишкова кількість, несумісний конфіг
    або неочікуваний namespace — усе це кидає RuntimeError до будь-якого create/upsert."""
    existing_names = list_index_names(pc)
    fixed_exists = FIXED_INDEX_NAME in existing_names
    semantic_exists = SEMANTIC_INDEX_NAME in existing_names

    if not fixed_exists and not semantic_exists:
        return "create_both", None

    if fixed_exists != semantic_exists:
        raise RuntimeError(
            "Рівно один із цільових індексів (arxiv-chunks-fixed / arxiv-chunks-semantic) "
            "існує, а інший відсутній — мутація заборонена до ручного розбору стану обох цілей"
        )

    fixed_count = _inspect_existing_target(pc, FIXED_INDEX_NAME, fixed_expected_count)
    semantic_count = _inspect_existing_target(pc, SEMANTIC_INDEX_NAME, semantic_expected_count)
    return "reuse_both", {FIXED_INDEX_NAME: fixed_count, SEMANTIC_INDEX_NAME: semantic_count}


def create_and_load_index(pc, index_name: str, expected_count: int, prepared_records: list[dict], upsert_desc: str):
    """Створює відсутній індекс і повністю завантажує його. Викликається лише після
    спільного рішення create_both для обох цілей одразу — ніколи для однієї цілі окремо."""
    pc.create_index(
        name=index_name,
        dimension=VECTOR_DIM,
        metric=METRIC,
        spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        timeout=-1,
    )
    wait_until_ready(pc, index_name)
    validate_index_config(pc, index_name)
    index = pc.Index(index_name)
    verified_total = upsert_prepared_records(index, prepared_records, upsert_desc)
    if verified_total != len(prepared_records):
        raise RuntimeError(f"Підтверджено {verified_total} записів замість {len(prepared_records)}")
    final_count = wait_for_final_count(index, expected_count)
    return index, final_count


# ---------- спільна перевірка схеми метаданих (fetch і query) ----------


def _validate_metadata_schema(meta, item_id: str) -> None:
    """Вимагає справжній Mapping (не лише об'єкт із keys()) рівно з шести очікуваних
    ключів; лаконічна помилка з id, без дампу вмісту."""
    if not isinstance(meta, Mapping):
        raise RuntimeError(f"Метадані для {item_id} не є mapping-об'єктом")
    if set(meta.keys()) != REQUIRED_METADATA_KEYS:
        raise RuntimeError(f"Метадані для {item_id} не мають точно очікуваних шести ключів")


def _coerce_int_field(meta, field_name: str, item_id: str) -> int:
    """Приймає лише справжнє числове значення (не bool), скінченне і математично
    цілочисельне (0, 0.0, 2007, 2007.0), і повертає його як int. Дробові значення,
    NaN/inf, bool, рядки, None та довільні об'єкти відхиляються лаконічною помилкою."""
    value = meta[field_name]
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise RuntimeError(f"Поле {field_name} для {item_id} не є дійсним числовим значенням")
    if not math.isfinite(value):
        raise RuntimeError(f"Поле {field_name} для {item_id} не є скінченним числом")
    if value != int(value):
        raise RuntimeError(f"Поле {field_name} для {item_id} не є цілочисельним значенням")
    return int(value)


def _metadata_matches_local(meta, local_metadata: dict, item_id: str) -> bool:
    chunk_num = _coerce_int_field(meta, "chunk_num", item_id)
    year = _coerce_int_field(meta, "year", item_id)
    return (
        meta["arxiv_id"] == local_metadata["arxiv_id"]
        and meta["title"] == local_metadata["title"]
        and meta["chunk_text"] == local_metadata["chunk_text"]
        and chunk_num == local_metadata["chunk_num"]
        and year == local_metadata["year"]
        and meta["category"] == local_metadata["category"]
    )


# ---------- обмежена перевірка fetch перших/останніх id (лише після точних кінцевих кількостей) ----------


def validate_first_last_fetch(index, prepared_records: list[dict]) -> None:
    """Одним обмеженим викликом fetch перевіряє перший і останній підготовлені id:
    точну відповідність вектора (atol=1e-6, rtol=0) і метаданих локальному запису.
    Ніколи не друкує вектор, сирий response, host, URL чи дамп метаданих."""
    if not prepared_records:
        raise RuntimeError("Немає підготовлених записів для перевірки fetch")
    first = prepared_records[0]
    last = prepared_records[-1]
    target_ids = [first["id"], last["id"]]
    response = index.fetch(ids=target_ids)
    vectors = response.vectors

    for record in (first, last):
        record_id = record["id"]
        if record_id not in vectors:
            raise RuntimeError(f"Fetch не повернув очікуваний id {record_id}")
        cloud_vector = vectors[record_id]
        values = np.asarray(cloud_vector.values, dtype=np.float32)
        if values.shape != (VECTOR_DIM,):
            raise RuntimeError(f"Невірна розмірність вектора fetch для id {record_id}")
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"Нескінченні або NaN значення у векторі fetch для id {record_id}")
        local_values = np.asarray(record["values"], dtype=np.float32)
        if not np.allclose(values, local_values, atol=1e-6, rtol=0):
            raise RuntimeError(f"Хмарний вектор fetch не збігається з локальним для id {record_id}")

        cloud_metadata = cloud_vector.metadata
        _validate_metadata_schema(cloud_metadata, record_id)
        if not _metadata_matches_local(cloud_metadata, record["metadata"], record_id):
            raise RuntimeError(f"Метадані fetch для id {record_id} не збігаються з локальним записом")


# ---------- пошук по чанках ----------


def query_chunks(index, vector: list, top_k: int = TOP_K) -> list:
    response = index.query(vector=vector, top_k=top_k, include_metadata=True, include_values=False)
    return response.matches


def validate_chunk_matches(matches: list, local_by_id: dict) -> None:
    if len(matches) != TOP_K:
        raise RuntimeError(f"Очікувалось {TOP_K} результатів, отримано {len(matches)}")
    scores = []
    for match in matches:
        if not np.isfinite(match.score):
            raise ValueError(f"Нескінченний або NaN score для {match.id}")
        if not (-1.0001 <= match.score <= 1.0001):
            raise ValueError(f"Score поза межами косинусної схожості для {match.id}: {match.score}")
        if match.id not in local_by_id:
            raise RuntimeError(f"Отримано id {match.id}, якого немає у локально підготовлених записах")
        local_record = local_by_id[match.id]
        meta = match.metadata
        _validate_metadata_schema(meta, match.id)
        if not _metadata_matches_local(meta, local_record, match.id):
            raise RuntimeError(f"Метадані результату {match.id} не збігаються з локальним джерелом")
        scores.append(float(match.score))
    if any(scores[i] > scores[i - 1] for i in range(1, len(scores))):
        raise RuntimeError("Отримані результати не впорядковані за спаданням score")


def _fragment(text: str, max_chars: int = 160) -> str:
    normalized = re.sub(r"\s+", " ", str(text)).strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rstrip() + "…"


def format_chunk_result(rank: int, strategy_label: str, match) -> str:
    meta = match.metadata
    _validate_metadata_schema(meta, match.id)
    chunk_num = _coerce_int_field(meta, "chunk_num", match.id)
    fragment = _fragment(meta.get("chunk_text", ""))
    return (
        f"{rank}. [{strategy_label}] score={match.score:.4f} | {meta.get('title')} | "
        f"{meta.get('arxiv_id')} | chunk {chunk_num} | {fragment}"
    )


def print_chunk_matches(strategy_label: str, matches: list) -> None:
    for rank, match in enumerate(matches, start=1):
        print(format_chunk_result(rank, strategy_label, match))


def main() -> None:
    # Увесь локальний шлях (дані, відбір, чанкінг, точні кількості, модель з кешу,
    # токенізатор, ембеддинги, підготовка записів, розмір payload) повинен повністю
    # завершитися до load_dotenv()/Pinecone(...) — пошкоджений локальний вхід не
    # повинен спричиняти споживання облікових даних чи звернення до хмари.
    df = load_local_data()
    selected = select_longest_articles(df)

    fixed_records = generate_fixed_records(selected)
    semantic_records = generate_semantic_records(selected)
    assert_exact_chunk_counts(fixed_records, semantic_records)

    boundary_stats = compute_boundary_stats(selected)
    print(
        f"Фіксовані чанки: {len(fixed_records)}; семантичні чанки: {len(semantic_records)}"
    )
    print(
        f"Внутрішні межі фіксованих чанків: {boundary_stats['total_internal_boundaries']} усього, "
        f"{boundary_stats['aligned_with_sentence_end']} збігаються з кінцем речення, "
        f"{boundary_stats['inside_sentence']} потрапляють усередину речення"
    )

    model = load_model()
    max_token_count = validate_token_lengths(model, fixed_records + semantic_records)
    print(f"Максимальна виміряна довжина токенів (з урахуванням спецтокенів): {max_token_count}")

    fixed_embeddings = encode_records(model, fixed_records)
    semantic_embeddings = encode_records(model, semantic_records)

    fixed_prepared = prepare_pinecone_records(fixed_records, fixed_embeddings)
    semantic_prepared = prepare_pinecone_records(semantic_records, semantic_embeddings)
    validate_payload_sizes(fixed_prepared)
    validate_payload_sizes(semantic_prepared)

    # Локальний шлях завершено без помилок — лише тепер дозволено споживати .env і хмару.
    load_dotenv()
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    decision, existing_counts = inspect_dual_targets(pc, len(fixed_prepared), len(semantic_prepared))
    if decision == "create_both":
        fixed_index, fixed_count = create_and_load_index(
            pc, FIXED_INDEX_NAME, len(fixed_prepared), fixed_prepared, "Завантаження фіксованих чанків у Pinecone"
        )
        semantic_index, semantic_count = create_and_load_index(
            pc, SEMANTIC_INDEX_NAME, len(semantic_prepared), semantic_prepared, "Завантаження семантичних чанків у Pinecone"
        )
    else:
        fixed_index = pc.Index(FIXED_INDEX_NAME)
        semantic_index = pc.Index(SEMANTIC_INDEX_NAME)
        fixed_count = existing_counts[FIXED_INDEX_NAME]
        semantic_count = existing_counts[SEMANTIC_INDEX_NAME]

    print(f"{FIXED_INDEX_NAME}: {fixed_count} векторів")
    print(f"{SEMANTIC_INDEX_NAME}: {semantic_count} векторів")

    validate_first_last_fetch(fixed_index, fixed_prepared)
    validate_first_last_fetch(semantic_index, semantic_prepared)

    fixed_by_id = {record["chunk_id"]: record for record in fixed_records}
    semantic_by_id = {record["chunk_id"]: record for record in semantic_records}

    # Далі — лише читання: три запити × два індекси = шість блоків топ-5; кожен
    # результат додатково звіряється з локально підготовленими записами.
    for query_text in QUERIES:
        vector = encode_query_vector(model, query_text)
        print(f"\n=== Запит: \"{query_text}\" ===")

        fixed_matches = query_chunks(fixed_index, vector)
        validate_chunk_matches(fixed_matches, fixed_by_id)
        print_chunk_matches("fixed", fixed_matches)

        semantic_matches = query_chunks(semantic_index, vector)
        validate_chunk_matches(semantic_matches, semantic_by_id)
        print_chunk_matches("semantic", semantic_matches)


if __name__ == "__main__":
    main()
