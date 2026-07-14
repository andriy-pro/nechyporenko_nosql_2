import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# Завантажуємо локальні ембеддинги в індекс Pinecone arxiv-papers. Скрипт розрізняє три
# стани індексу: відсутній (створюємо і заповнюємо), повний (перевикористовуємо без
# жодного запису), частковий (зупиняємось, бо безпечного автоматичного продовження немає).
INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
EXPECTED_ROW_COUNT = 10_000
BATCH_SIZE = 100  # тримаємо запит нижче ліміту Pinecone у 2 MB для 768-вимірних векторів з метаданими
METRIC = "cosine"
CLOUD = "aws"
REGION = "us-east-1"
ABSTRACT_MAX_CHARS = 500
AUTHORS_MAX_CHARS = 200
# Створення serverless-індексу асинхронне, тому окремо чекаємо стану ready. Після
# upsert статистика оновлюється з eventual consistency, тож фінальний count також
# перевіряємо циклом з обмеженим таймаутом.
READY_POLL_TIMEOUT_SECONDS = 120
READY_POLL_INTERVAL_SECONDS = 2
FINAL_COUNT_POLL_TIMEOUT_SECONDS = 4_200
FINAL_COUNT_POLL_INTERVAL_SECONDS = 5

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])


def load_data():
    """Читає підготовлений датасет і відповідні ембеддинги, перевіряє узгодженість."""
    df = pd.read_parquet(INPUT_PARQUET)
    embeddings = np.load(INPUT_EMBEDDINGS)

    if len(df) != EXPECTED_ROW_COUNT or embeddings.shape[0] != EXPECTED_ROW_COUNT:
        raise ValueError(
            f"Очікується рівно {EXPECTED_ROW_COUNT} рядків, "
            f"отримано df={len(df)}, embeddings={embeddings.shape[0]}"
        )
    if len(df) != embeddings.shape[0]:
        raise ValueError("Кількість рядків датафрейму й ембеддингів не збігається")
    if embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(f"Очікується розмірність {VECTOR_DIM}, отримано {embeddings.shape[1]}")
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("Ембеддинги містять нескінченні або NaN значення")

    return df, embeddings


def wait_until_ready(timeout_seconds: int = READY_POLL_TIMEOUT_SECONDS) -> None:
    """Очікує переходу індексу у стан ready з обмеженим таймаутом."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if pc.describe_index(INDEX_NAME).status.ready:
            return
        time.sleep(READY_POLL_INTERVAL_SECONDS)
    raise TimeoutError("Індекс не перейшов у стан ready за відведений час")


# Невідповідна розмірність призвела б до помилки під час запису чи пошуку, а інша
# метрика могла б змінити ранжування, тому конфігурацію звіряємо до роботи з індексом.
def validate_index_config() -> None:
    """Перевіряє точну конфігурацію індексу; ніколи не звертається до host чи повного дескриптора."""
    desc = pc.describe_index(INDEX_NAME)
    config_ok = (
        desc.status.ready is True
        and desc.dimension == VECTOR_DIM
        and desc.metric == METRIC
        and desc.spec.serverless.cloud == CLOUD
        and desc.spec.serverless.region == REGION
    )
    if not config_ok:
        raise RuntimeError(
            f"Конфігурація індексу {INDEX_NAME} не відповідає очікуваній "
            f"(dimension={VECTOR_DIM}, metric={METRIC}, cloud={CLOUD}, region={REGION})."
        )


def ensure_index():
    """Створює індекс arxiv-papers, якщо він відсутній, перевіряє конфігурацію і повертає (підключення, чи створено зараз)."""
    existing_names = [idx["name"] for idx in pc.list_indexes()]
    created_now = INDEX_NAME not in existing_names
    if created_now:
        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
            timeout=-1,
        )
    wait_until_ready()
    validate_index_config()
    return pc.Index(INDEX_NAME), created_now


def get_default_namespace_count(index) -> int:
    """Читає поточну кількість векторів у дефолтному namespace."""
    stats = index.describe_index_stats()
    default_ns = stats.namespaces.get("", None)
    return default_ns.vector_count if default_ns else 0


def wait_for_final_count(
    index,
    expected_count: int,
    timeout_seconds: int = FINAL_COUNT_POLL_TIMEOUT_SECONDS,
) -> int:
    """Очікує, поки total_vector_count досягне очікуваного значення (Pinecone узгоджує дані не миттєво)."""
    deadline = time.monotonic() + timeout_seconds
    count = get_default_namespace_count(index)
    while count != expected_count and time.monotonic() < deadline:
        time.sleep(FINAL_COUNT_POLL_INTERVAL_SECONDS)
        count = get_default_namespace_count(index)
    if count != expected_count:
        raise TimeoutError(
            f"Індекс не досяг очікуваної кількості {expected_count} за відведений час "
            f"(останнє спостережене значення: {count})"
        )
    return count


def prepare_records(df: pd.DataFrame, embeddings: np.ndarray, start: int, end: int) -> list[dict]:
    """Формує записи Pinecone (id, values, metadata) для діапазону рядків [start, end)."""
    records = []
    for i in range(start, end):
        row = df.iloc[i]
        metadata = {
            "arxiv_id": str(row["id"]),
            "title": str(row["title"]),
            # abstract обрізається до 500 символів: Pinecone обмежує метадані одного
            # вектора до 40 KB, а повний текст лишається доступним у parquet за arxiv_id.
            "abstract": str(row["abstract"])[:ABSTRACT_MAX_CHARS],
            "authors": str(row["authors"])[:AUTHORS_MAX_CHARS],
            "year": int(row["year"]),
            "category": str(row["category"]),
        }
        records.append(
            {
                # Стабільний id виду paper_<номер рядка>: за ним завжди можна повернутися
                # і до повного запису в parquet, і до відповідного рядка масиву ембеддингів.
                "id": f"paper_{i}",
                "values": embeddings[i].tolist(),
                "metadata": metadata,
            }
        )
    return records


def upsert_records(index, records: list[dict]) -> int:
    """Завантажує записи батчами по BATCH_SIZE, звіряє кожну відповідь і повертає підтверджену суму."""
    verified_total = 0
    for start in tqdm(range(0, len(records), BATCH_SIZE), desc="Завантаження в Pinecone"):
        batch = records[start : start + BATCH_SIZE]
        response = index.upsert(vectors=batch)
        if response.upserted_count != len(batch):
            raise RuntimeError(
                f"Батч, що починається з позиції {start}: очікувалось {len(batch)} "
                f"підтверджених записів, отримано {response.upserted_count}"
            )
        verified_total += response.upserted_count
    return verified_total


def main() -> None:
    # Локальні дані перевіряються до будь-якої операції з хмарою, щоб пошкоджений
    # або відсутній вхід не міг спричинити створення індексу без завантаження.
    df, embeddings = load_data()

    index, created_now = ensure_index()

    # Індекс уже існував: повний — просто повідомляємо кількість і виходимо; частковий —
    # небезпечний стан, бо невідомо, які саме вектори вже там, тому скрипт свідомо
    # зупиняється замість вгадувати, як довантажити.
    if not created_now:
        count = get_default_namespace_count(index)
        if count == EXPECTED_ROW_COUNT:
            print(f"Загальна кількість векторів в індексі: {count}")
            return
        raise RuntimeError(
            f"Індекс {INDEX_NAME} вже існує, але містить {count} векторів "
            f"замість очікуваних {EXPECTED_ROW_COUNT}. Автоматичне довантаження не виконується."
        )

    records = prepare_records(df, embeddings, 0, len(df))
    verified_total = upsert_records(index, records)
    if verified_total != len(records):
        raise RuntimeError(
            f"Підтверджено {verified_total} записів замість {len(records)} — довантаження зупинено."
        )

    final_count = wait_for_final_count(index, EXPECTED_ROW_COUNT)
    print(f"Загальна кількість векторів в індексі: {final_count}")


if __name__ == "__main__":
    main()
