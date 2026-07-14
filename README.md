# Семантичний пошук за науковими статтями

Пошуковий рушій для наукових статей на основі векторних ембеддингів, індексу Pinecone та гібридного пошуку (BM25 + векторний пошук через RRF).

## Середовище

Потрібні: Python 3.12, обліковий запис Pinecone (Starter), доступ до датасету arXiv (Kaggle).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Створіть файл `.env` у корені проєкту з ключем:

```
PINECONE_API_KEY=<ваш ключ>
```

## Частина 1 — Підготовка даних

Датасет [arXiv Dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) (файл `arxiv-metadata-oai-snapshot.json`) завантажено вручну з офіційної сторінки Kaggle. Як альтернативу можна скористатися командою `kaggle datasets download -d Cornell-University/arxiv` за наявності налаштованого Kaggle CLI.

Запуск:

```bash
python scripts/01_prepare_data.py
```

Вивід:

```
Читаємо датасет: 10000it [00:00, 79470.24it/s]

Завантажено статей: 10000

Розподіл за категоріями (топ-10):
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Розподіл за роками:
year
2007    10000
Name: count, dtype: int64

Приклад запису:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and   LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is presented for the production of massive photon pairs at hadron colliders. All next-to-leading order perturbative contributions from quark-antiquark, gluon-(anti)quark, and gluon-gluon subprocesses are included, as well as all-orders resummation of initial-state gluon radiation valid at next-to-next-to-leading logarithmic accuracy. The region of phase space is specified in which the calculation is most reliable. Good agreement is demonstrated with data from the Fermilab Tevatron, and predictions are made for more detailed tests with CDF and DO data. Predictions are shown for distributions of diphoton pairs produced at the energy of the Large Hadron Collider (LHC). Distributions of the diphoton pairs from the decay of a Higgs boson are contrasted with those produced from QCD processes at the LHC, showing that enhanced sensitivity to the signal can be obtained with judicious selection of events.', 'authors': 'Balázs C., Berger E. L., Nadolsky P. M., Yuan C. -P.', 'year': 2007, 'category': 'hep-ph'}

Збережено в data/arxiv_subset.parquet
```

### Вибір векторної бази

Pinecone — пропрієтарний керований сервіс: інфраструктуру, оновлення та
масштабування бере на себе провайдер. Qdrant і Chroma мають відкритий код за
ліцензією Apache 2.0, але пропонують різні варіанти використання. Qdrant можна
розгорнути самостійно або взяти керовану версію; я б обрав його, коли потрібні
контроль над інфраструктурою та розвинена фільтрація за метаданими. Chroma має
простий локальний режим, а також server і cloud deployment, тому для мене це
зручний варіант для навчання та швидкого прототипу. Pinecone я обрав би для
production-сервісу, якщо важливі мінімальні витрати на супровід. Назвати одну
базу найшвидшою без однакового benchmark не можна: результат залежить від
кількості й розмірності векторів, фільтрів, типу індексу та ресурсів.

Джерела: [Pinecone architecture](https://docs.pinecone.io/guides/get-started/database-architecture),
[Pinecone Terms](https://www.pinecone.io/terms/),
[Qdrant installation](https://qdrant.tech/documentation/installation/),
[Chroma Open Source](https://docs.trychroma.com/docs/overview/oss).

### Вибір моделі

[`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
— універсальна sentence-transformers модель для речень і абзаців, яку можна
використовувати для semantic search, clustering і sentence similarity.
SPECTER2 натомість створена для наукових документів: базову модель
навчали на понад шести мільйонах triplets, побудованих за зв’язками цитування.
У [картці SPECTER2](https://huggingface.co/allenai/specter2_base) формати задач
перелічено так: “Classification, Regression, Proximity (Retrieval), Adhoc
Search”. Саме доменна орієнтація на наукові статті є головною причиною вибору
SPECTER2 для цієї роботи, тоді як MiniLM доречніша як компактна універсальна
модель.

`specter2_base` є базовою моделлю, а картка рекомендує підключати відповідний
adapter для найкращого результату в конкретній задачі. У цій роботі я залишаю
`specter2_base`, оскільки саме цей варіант заданий в умові; для окремої
production-системи додатково перевірив би proximity adapter для пошуку схожих
статей і adhoc-query adapter для коротких текстових запитів.

### Метрика схожості

Картка `specter2_base` не містить прямої рекомендації обрати `cosine`,
`dotproduct` або `euclidean`. В
[описі навчання SPECTER2](https://allenai.org/blog/specter2-adapting-scientific-document-embeddings-to-multiple-fields-and-task-formats-c95686c06567)
йдеться про евклідову відстань між позитивними й негативними citation
triplets, але це критерій навчання, а не обов’язкова конфігурація векторного
індексу. Для індексу цієї роботи я використаю `cosine`, тому що
`02_embed.py` створює нормалізовані вектори. Явний вибір метрики важливий:
індекс має порівнювати вектори так само, як це передбачає embedding pipeline,
інакше порядок результатів може змінитися. Для одиничних векторів cosine, dot
product і L₂ пов’язані монотонно, тому дадуть однакове ранжування.

Ембеддинги для всіх статей отримуються скриптом `02_embed.py`:

```bash
python scripts/02_embed.py
```

Вивід:

```
Оброблено текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.0
Збережено в embeddings/embeddings.npy
```

### Чому cosine similarity дорівнює dot product

Косинусна схожість визначається як

$$
\cos(\theta) = \frac{a \cdot b}{\lVert a \rVert\,\lVert b \rVert}.
$$

Після нормалізації обидва вектори мають одиничну довжину:
`‖a‖ = ‖b‖ = 1`. Знаменник тоді дорівнює одиниці, тому
`cos(θ) = a · b`. Отже, cosine similarity і dot product мають однакові числові
значення та дають той самий порядок результатів. Для L₂ також виконується
`‖a − b‖² = 2 − 2(a · b)`, тому на одиничних векторах мінімальна L₂-відстань
відповідає максимальній cosine similarity.

## Частина 2 — Індекс Pinecone і завантаження метаданих

Індекс `arxiv-papers` та завантаження векторів створюються скриптом `03_load_to_pinecone.py`:

```bash
python scripts/03_load_to_pinecone.py
```

Вивід:

```
Загальна кількість векторів в індексі: 10000
```

Поле `abstract` у метаданих обрізається до 500 символів, щоб метадані одного вектора Pinecone лишались компактними; повний текст анотації зберігається в `data/arxiv_subset.parquet` і його завжди можна підтягнути за `arxiv_id` після пошуку.

## Частина 3 — Пошукові запити

Семантичний пошук, буквальний і додатковий фільтр за останні п'ять років, а також фільтр за старішими статтями виконуються скриптом `04_search.py`:

```bash
python scripts/04_search.py
```

Вивід:

```
=== Чистий семантичний пошук: "teaching machines to recognize objects in pictures" ===
1. score=0.8288 | Capturing knots in polymers | cond-mat.soft | 2007 | This paper visualizes a knot reduction algorithm
2. score=0.8263 | Symbolic sensors : one solution to the numerical-symbolic interface | physics.ins-det | 2007 | This paper introduces the concept of symbolic sensor as an extension of the smart sensor one. Then, the links between the physical world and the symbolic one ar…
3. score=0.8256 | The Mathematics | math.HO | 2007 | This is an essay that considering the knowledge structure and language of a different nature, attempts to build on an explanation of the object of study and cha…
4. score=0.8170 | Modeling the field of laser welding melt pool by RBFNN | physics.comp-ph | 2007 | Efficient control of a laser welding process requires the reliable prediction of process behavior. A statistical method of field modeling, based on normalized R…
5. score=0.8146 | Why should anyone care about computing with anyons? | quant-ph | 2007 | In this article we present a pedagogical introduction of the main ideas and recent advances in the area of topological quantum computation. We give an overview…

=== Фільтр A (буквальний): reinforcement learning, cs.LG, 2022–2026 ===
Результатів немає: увесь прийнятий датасет містить лише статті 2007 року, тому буквальне вікно 2022–2026 не перетинається з наявними даними.

=== Фільтр A (додатково, відносно датасету): reinforcement learning, cs.LG, 2003–2007 (останні 5 років у межах наявних даних) ===
1. score=0.7803 | A neural network approach to ordinal regression | cs.LG | 2007 | Ordinal regression is an important type of learning, which has properties of both classification and regression. Here we describe a simple and effective approac…
2. score=0.7706 | Supervised Feature Selection via Dependence Estimation | cs.LG | 2007 | We introduce a framework for filtering features that employs the Hilbert-Schmidt Independence Criterion (HSIC) as a measure of dependence between the features a…
3. score=0.7666 | A Novel Model of Working Set Selection for SMO Decomposition Methods | cs.LG | 2007 | In the process of training Support Vector Machines (SVMs) by decomposition methods, working set selection is an important technique, and some exciting schemes w…
4. score=0.7662 | Statistical Mechanics of Nonlinear On-line Learning for Ensemble   Teachers | cs.LG | 2007 | We analyze the generalization performance of a student in a model composed of nonlinear perceptrons: a true teacher, ensemble teachers, and the student. We calc…
5. score=0.7640 | Parametric Learning and Monte Carlo Optimization | cs.LG | 2007 | This paper uncovers and explores the close relationship between Monte Carlo Optimization of a parametrized integral (MCO), Parametric machine-Learning (PL), and…

=== Фільтр B: старіші статті (year < 2015), без обмеження категорії ===
1. score=0.9067 | Non-relativistic Quantum Mechanics versus Quantum Field Theories | hep-ph | 2007 | We briefly review the derivation of a non-relativistic quantum mechanics description of a weakly bound non-relativistic system from the underlying quantum field…
2. score=0.8962 | Kinetic Equations for Quantum Many-Particle Systems | math-ph | 2007 | The current status of the derivation of kinetic equations from quantum many-particle dynamics is reviewed.
3. score=0.8855 | New Insights on Time-Symmetry in Quantum Mechanics | quant-ph | 2007 | A review of new aspects concerning time-symmetry in Quantum Mechanics.
4. score=0.8802 | Monte Carlo Methods in Quantum Field Theory | hep-lat | 2007 | In these lecture notes some applications of Monte Carlo integration methods in Quantum Field Theory - in particular in Quantum Chromodynamics - are introduced a…
5. score=0.8742 | The physical meaning of Lagrange multipliers | physics.ed-ph | 2007 | A rule to assign a physical meaning to Lagrange multipliers is discussed. Examples from mechanics, statistical mechanics and quantum mechanics are given.
```

Буквальне вікно «останні п'ять років» порожнє, бо прийнятий датасет детерміновано містить лише статті 2007 року (перші 10 000 валідних записів датасету без перемішування). Додатковий приклад вище демонструє той самий фільтр за категорією та роком, але у вікні, обчисленому відносно фактичного діапазону років датасету, а не поточної дати.

### Порівняння результатів

Нефільтрована топ-5 для запиту `teaching machines to recognize objects in pictures` виглядає слабко релевантною: жодна з повернених статей не присвячена безпосередньо розпізнаванню об'єктів на зображеннях. Найближчими за змістом є хіба що *Symbolic sensors* через зв'язок фізичного світу із символьним та *Modeling the field of laser welding melt pool by RBFNN* через застосування нейромережі. Решта результатів стосуються полімерів, математики або квантових обчислень. Близькі значення score (`0.815–0.829`) також показують, що серед знайдених документів немає очевидного лідера, а вибірка зі статей 2007 року з великою часткою фізики й математики погано відповідає такому запиту.

Для запиту про reinforcement learning фільтр `category = cs.LG` утримує видачу в галузі машинного навчання: до топ-5 увійшли роботи про ordinal regression, feature selection, SVM, online learning і Monte Carlo optimization. Водночас серед цих п'яти статей немає роботи безпосередньо про reinforcement learning. Отже, фільтр гарантує потрібну категорію, але не може компенсувати відсутність достатньо близьких документів у вибірці. Порівнювати цю видачу з нефільтрованою топ-5 треба обережно, оскільки в прикладах використовуються різні текстові запити.

Порожній результат за 2022–2026 роки є коректною відповіддю, а не помилкою: всі прийняті записи мають рік 2007, тому календарне вікно не перетинається з даними. Додатковий приклад за 2003–2007 роки підтверджує працездатність фільтрації за роком і категорією на фактичному діапазоні датасету. Це водночас показує обмеження вибірки: вона не репрезентативна за часом, тому відносне вікно корисне лише як окрема демонстрація і не замінює буквальний фільтр за останні п'ять календарних років.

### Локальне порівняння метрик (cosine, dot product, L2)

`04_search.py` також обчислює cosine similarity, dot product і L2-відстань локально на повному масиві `embeddings/embeddings.npy` (10 000 × 768) для того самого запиту `teaching machines to recognize objects in pictures`, незалежно від Pinecone.

Вивід:

```
=== Локальний топ-5 за cosine similarity (більше — краще) ===
1. paper_378 | 0.8294 | Capturing knots in polymers | cond-mat.soft | 2007
2. paper_3350 | 0.8260 | Symbolic sensors : one solution to the numerical-symbolic interface | physics.ins-det | 2007
3. paper_4115 | 0.8254 | The Mathematics | math.HO | 2007
4. paper_610 | 0.8181 | Modeling the field of laser welding melt pool by RBFNN | physics.comp-ph | 2007
5. paper_3181 | 0.8142 | Python for Education: Computational Methods for Nonlinear Systems | nlin.CD | 2007

=== Локальний топ-5 за dot product (більше — краще) ===
1. paper_378 | 0.8294 | Capturing knots in polymers | cond-mat.soft | 2007
2. paper_3350 | 0.8260 | Symbolic sensors : one solution to the numerical-symbolic interface | physics.ins-det | 2007
3. paper_4115 | 0.8254 | The Mathematics | math.HO | 2007
4. paper_610 | 0.8181 | Modeling the field of laser welding melt pool by RBFNN | physics.comp-ph | 2007
5. paper_3181 | 0.8142 | Python for Education: Computational Methods for Nonlinear Systems | nlin.CD | 2007

=== Локальний топ-5 за L2 distance (менше — краще) ===
1. paper_378 | 0.5842 | Capturing knots in polymers | cond-mat.soft | 2007
2. paper_3350 | 0.5899 | Symbolic sensors : one solution to the numerical-symbolic interface | physics.ins-det | 2007
3. paper_4115 | 0.5910 | The Mathematics | math.HO | 2007
4. paper_610 | 0.6032 | Modeling the field of laser welding melt pool by RBFNN | physics.comp-ph | 2007
5. paper_3181 | 0.6095 | Python for Education: Computational Methods for Nonlinear Systems | nlin.CD | 2007

Інваріант: топ-5 cosine і dot product збігаються порядково: True; топ-5 cosine і L2 збігаються порядково: True
Максимальна розбіжність cosine vs dot на всьому масиві (10000 записів): 1.79e-07 (допуск 2e-06)
Максимальна розбіжність L2² vs (2 - 2·dot) на всьому масиві (10000 записів): 7.75e-07 (допуск 2e-06)
```

Порівняно з раніше зафіксованим Pinecone-пошуком для того самого запиту (розділ вище): перші чотири позиції (`Capturing knots in polymers`, `Symbolic sensors : one solution to the numerical-symbolic interface`, `The Mathematics`, `Modeling the field of laser welding melt pool by RBFNN`) збігаються порядково; п'ята позиція відрізняється — Pinecone повернув `Why should anyone care about computing with anyons?`, а точний локальний cosine — `Python for Education: Computational Methods for Nonlinear Systems`. Порядкового збігу немає (4 з 5 позицій ідентичні). Документація Pinecone описує індексацію щільних векторів як наближений (ANN) пошук, тому ця розбіжність узгоджується з наближеним пошуком, але одне це порівняння не ізолює й не доводить точну причину — можливі й інші, тут не виміряні фактори. Локальні математичні інваріанти (cosine/dot/L2, вище) перевірені незалежно від цього порівняння і залишаються справедливими.

### Висновки щодо метрик

Cosine similarity і dot product дали однаковий top-5, тому що ембеддинги документів і запиту нормалізовані до одиничної довжини. Cosine similarity — це dot product, поділений на добуток норм векторів, а для одиничних векторів знаменник дорівнює 1. У цьому запуску максимальна різниця між двома значеннями на всіх 10 000 векторах становила приблизно `1.8e-07`, тобто залишилася на рівні похибки обчислень `float32`.

L2 також не змінила top-5. Для одиничних векторів виконується співвідношення `L2² = 2 − 2·dot`: що більший dot product, то менша L2-відстань. Ця залежність монотонна, тому сортування за зменшенням cosine/dot і за збільшенням L2 дає той самий порядок статей, хоча числові значення метрик різні.

Без нормалізації dot product залежав би не лише від напрямку, а й від довжини векторів: вектори з більшою нормою могли б отримувати вищі оцінки навіть за гіршого змістового збігу. L2 теж враховувала б одночасно напрямок і довжину, тому рейтинги за cosine, dot product і L2 могли б розійтися. Cosine similarity за означенням нормує довжини, а отже залишається нечутливою до масштабу векторів.

## Частина 4 — Чанкінг і порівняння стратегій

Скрипт `05_chunking.py` порівнює дві стратегії розбиття довгих анотацій на чанки — чанкінг фіксованого розміру та семантичний чанкінг на основі речень — на 30 найдовших анотаціях прийнятого датасету, з окремим індексуванням і пошуком по кожній стратегії.

Запуск:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python scripts/05_chunking.py
```

### Параметри

- Детермінований відбір: 30 анотацій з найбільшою кількістю слів (розділених пробілами), спадання за кількістю слів, зростання за вихідною позицією рядка як тайбрейк.
- Фіксований чанкінг: вікно 150 слів, перекриття 30 слів (крок 120 слів).
- Семантичний чанкінг: жадібне пакування цілих речень у чанк з лімітом 150 слів; речення ніколи не розрізається.
- Кодування чанка: `title + " [SEP] " + chunk_text`, модель `allenai/specter2_base`, нормалізовані вектори.

### Фактичні результати

```
Фіксовані чанки: 90; семантичні чанки: 90
Внутрішні межі фіксованих чанків: 60 усього, 3 збігаються з кінцем речення, 57 потрапляють усередину речення
Максимальна виміряна довжина токенів (з урахуванням спецтокенів): 369 (ліміт моделі: 512)
```

Ембеддинги обох наборів — форма `(90, 768)`, `float32`, усі значення скінченні, норма кожного вектора в межах `[0.999, 1.001]`. Розмір компактного JSON-payload для кожного з двох батчів (по 90 записів) — 1 549 612 та 1 539 551 байт, обидва нижче ліміту 2 000 000 байт.

Індекси Pinecone після завантаження:

```
arxiv-chunks-fixed: 90 векторів
arxiv-chunks-semantic: 90 векторів
```

### Результати пошуку

```
=== Запит: "gamma-ray burst afterglows and high-energy emission" ===
1. [fixed] score=0.8615 | High energy afterglows and flares from Gamma-Ray Burst by Inverse   Compton emission | 0705.4061 | chunk 0 | We perform a detailed study of inverse Compton (IC) emission for a fireball undergoing external shock (ES) in either a uniform or a wind-like interstellar mediu…
2. [fixed] score=0.8538 | High energy afterglows and flares from Gamma-Ray Burst by Inverse   Compton emission | 0705.4061 | chunk 2 | flares can be detected by GLAST. One important prediction of the DES model is the simultaneity between low and high energy flares. To test this simultaneity, th…
3. [fixed] score=0.8527 | Swift observations of GRB 060614: an anomalous burst with a well behaved   afterglow | 0704.2235 | chunk 2 | Ep continues to decrease through the XRT energy band and exits it at about 500s after the trigger. The average Ep of the burst is likely < 24 keV but larger tha…
4. [fixed] score=0.8510 | High energy afterglows and flares from Gamma-Ray Burst by Inverse   Compton emission | 0705.4061 | chunk 1 | that if most of the emission occurs when the fireball is in the fast cooling regime, then a substantial GeV emission is expected both for a short (standard ES)…
5. [fixed] score=0.8382 | Swift observations of GRB 060614: an anomalous burst with a well behaved   afterglow | 0704.2235 | chunk 1 | a Swift burst. The optical, UV and X-rays afterglow light curves have also an earlier break at ~30 ks. In the optical, there is strong spectral evolution around…
1. [semantic] score=0.8733 | High energy afterglows and flares from Gamma-Ray Burst by Inverse   Compton emission | 0705.4061 | chunk 0 | We perform a detailed study of inverse Compton (IC) emission for a fireball undergoing external shock (ES) in either a uniform or a wind-like interstellar mediu…
2. [semantic] score=0.8683 | High energy afterglows and flares from Gamma-Ray Burst by Inverse   Compton emission | 0705.4061 | chunk 2 | To test this simultaneity, the peak energies of both flares need to fall below or within the observational bands. We predict that X-ray flares with peak energy…
3. [semantic] score=0.8490 | High energy afterglows and flares from Gamma-Ray Burst by Inverse   Compton emission | 0705.4061 | chunk 1 | We find that if most of the emission occurs when the fireball is in the fast cooling regime, then a substantial GeV emission is expected both for a short (stand…
4. [semantic] score=0.8404 | Swift observations of GRB 060614: an anomalous burst with a well behaved   afterglow | 0704.2235 | chunk 2 | The initial peak observed by BAT is however distinctly harder than the rest with Ep ~300 keV as measured by Konus Wind. Considering the time-averaged spectral p…
5. [semantic] score=0.8334 | Swift observations of GRB 060614: an anomalous burst with a well behaved   afterglow | 0704.2235 | chunk 1 | In the optical, there is strong spectral evolution around this break, suggesting the passage of a break frequency through the optical/UV band. The very blue spe…

=== Запит: "dark matter distribution in galaxies and clusters" ===
1. [fixed] score=0.8329 | Dark matter in the Milky Way, II. the HI gas distribution as a tracer of   the gravitational potential | 0704.3925 | chunk 0 | Context. Gas within a galaxy is forced to establish pressure balance against gravitational forces. The shape of an unperturbed gaseous disk can be used to const…
2. [fixed] score=0.8244 | The VVDS type-1 AGN sample: The faint end of the luminosity function | 0704.1660 | chunk 2 | density shifts significantly towards lower redshift going to lower luminosity objects. This result, already found in a number of X-ray selected samples of AGN,…
3. [fixed] score=0.8238 | Dark matter in the Milky Way, II. the HI gas distribution as a tracer of   the gravitational potential | 0704.3925 | chunk 2 | to R = 30 kpc. Conclusions. Our mass model supports previous proposals that the giant stellar ring structure is due to a merging dwarf galaxy. The fact that the…
4. [fixed] score=0.8231 | The Evolution of Dark Matter Halo Properties in Clusters, Filaments,   Sheets and Voids | 0704.2595 | chunk 2 | and sheets is strongly aligned with the filament or the sheet. Such halo-LSS alignments may be of importance in weak lensing analyses of cosmic shear. A questio…
5. [fixed] score=0.8176 | The Evolution of Dark Matter Halo Properties in Clusters, Filaments,   Sheets and Voids | 0704.2595 | chunk 0 | We use a series of N-body simulations of the LCDM cosmology to investigate the redshift evolution since z=1 of the properties and alignment with the large-scale…
1. [semantic] score=0.8451 | Dark matter in the Milky Way, II. the HI gas distribution as a tracer of   the gravitational potential | 0704.3925 | chunk 2 | The fact that the majority of the dark matter in the Milky Way for $R \la 40$ kpc can be successfully modeled by a self-gravitating isothermal disk raises the q…
2. [semantic] score=0.8357 | Dark matter in the Milky Way, II. the HI gas distribution as a tracer of   the gravitational potential | 0704.3925 | chunk 0 | Context. Gas within a galaxy is forced to establish pressure balance against gravitational forces. The shape of an unperturbed gaseous disk can be used to const…
3. [semantic] score=0.8327 | The Evolution of Dark Matter Halo Properties in Clusters, Filaments,   Sheets and Voids | 0704.2595 | chunk 0 | We use a series of N-body simulations of the LCDM cosmology to investigate the redshift evolution since z=1 of the properties and alignment with the large-scale…
4. [semantic] score=0.8296 | The VVDS type-1 AGN sample: The faint end of the luminosity function | 0704.1660 | chunk 2 | This result, already found in a number of X-ray selected samples of AGN, is consistent with a scenario of "AGN cosmic downsizing", in which the density of more…
5. [semantic] score=0.8254 | Distribution of the very first PopIII stars and their relation to bright   z~6 quasars | 0705.3843 | chunk 0 | We discuss the link between dark matter halos hosting the first PopIII stars and the rare, massive, halos that are generally considered to host bright quasars a…

=== Запит: "detection and formation of extrasolar planets" ===
1. [fixed] score=0.8458 | A Systematic Study of the Final Masses of Gas Giant Planets | 0705.4343 | chunk 2 | The final mass can be up to the disk mass, when disk viscous evolution occurs faster than disk evaporation. In the outer region, planets capture only tiny amoun…
2. [fixed] score=0.8288 | An Imaging Survey for Extrasolar Planets around 45 Close, Young Stars   with SDI at the VLT and MMT | 0705.0066 | chunk 2 | best 20 of our survey stars, we attained 50% 5 sigma completeness for 6-10 M_Jup planets at semi-major axes of 20-40 AU. Thus, our completeness levels are suffi…
3. [fixed] score=0.8036 | The Spitzer c2d Survey of Weak-line T Tauri Stars II: New Constraints on   the Timescale for Planet Building | 0706.0563 | chunk 2 | Myr. We also find that none of the stars in our sample apparently older than ~10 Myrs have detectable circumstellar disks at wavelengths < 24 um. Also, we find…
4. [fixed] score=0.8024 | An Imaging Survey for Extrasolar Planets around 45 Close, Young Stars   with SDI at the VLT and MMT | 0705.0066 | chunk 0 | We present the results of a survey of 45 young (<250 Myr), close (<50 pc) stars with the Simultaneous Differential Imager (SDI) implemented at the VLT and the M…
5. [fixed] score=0.7915 | A Systematic Study of the Final Masses of Gas Giant Planets | 0705.4343 | chunk 0 | We construct an analytic model for the rate of gas accretion onto a planet embedded in a protoplanetary disk as a function of planetary mass, disk viscosity, di…
1. [semantic] score=0.8596 | A Systematic Study of the Final Masses of Gas Giant Planets | 0705.4343 | chunk 2 | In the outer region, planets capture only tiny amounts of gas within the lifetime of the disk to form Neptune-like planets. We derive analytic formulae for the…
2. [semantic] score=0.8364 | An Imaging Survey for Extrasolar Planets around 45 Close, Young Stars   with SDI at the VLT and MMT | 0705.0066 | chunk 2 | Thus, our completeness levels are sufficient to significantly test theoretical planet distributions. From our survey null result, we can rule out (at the 98% co…
3. [semantic] score=0.8231 | An Imaging Survey for Extrasolar Planets around 45 Close, Young Stars   with SDI at the VLT and MMT | 0705.0066 | chunk 0 | We present the results of a survey of 45 young (<250 Myr), close (<50 pc) stars with the Simultaneous Differential Imager (SDI) implemented at the VLT and the M…
4. [semantic] score=0.8034 | The Spitzer c2d Survey of Weak-line T Tauri Stars II: New Constraints on   the Timescale for Planet Building | 0706.0563 | chunk 2 | We also find that none of the stars in our sample apparently older than ~10 Myrs have detectable circumstellar disks at wavelengths < 24 um. Also, we find that…
5. [semantic] score=0.7992 | A Systematic Study of the Final Masses of Gas Giant Planets | 0705.4343 | chunk 0 | We construct an analytic model for the rate of gas accretion onto a planet embedded in a protoplanetary disk as a function of planetary mass, disk viscosity, di…
```

### Висновки щодо чанкінгу

Семантичні чанки в наших результатах виглядають більш осмисленими: їхні фрагменти починаються з цілого речення і читаються як завершена думка, наприклад, «To test this simultaneity, the peak energies…». Фіксовані чанки часто починаються з обірваного фрагмента на кшталт «flares can be detected by GLAST…» або «to R = 30 kpc. Conclusions…». Водночас top-5 у двох стратегій дуже схожі: здебільшого це ті самі статті й чанки, лише в дещо іншому порядку. Отже, на підставі трьох запитів можна сказати, що для наших анотацій семантичний підхід дав охайніші й цілісніші фрагменти, але це не доводить його перевагу для будь-якої задачі.

Розрізані речення були: із 60 внутрішніх меж фіксованих чанків 57 потрапили всередину речення, а лише 3 збіглися з його кінцем. Семантична стратегія речень не розрізає. Коли речення розірване, чанк містить лише частину думки без початку або завершення, тому модель кодує неповний зміст і вектор може відхилитися від справжньої теми фрагмента. Через це пошук може недооцінити релевантний чанк, якщо ключова фраза залишилася в сусідньому, або підняти уривок, який без повного контексту здається доречнішим.

Overlap у 30 слів означає, що кожен наступний фіксований чанк повторює останні 30 слів попереднього. Завдяки цьому текст біля межі потрапляє у два вектори, що підвищує шанс зберегти його зміст під час пошуку. Ціна такого перекриття — крок 120 слів замість 150, а отже більше чанків, векторів і використаної пам’яті. Збільшення overlap посилює дублювання та збільшує кількість чанків; зменшення скорочує витрати, але залишає менше спільного контексту біля меж. Overlap не усуває розрізання речень, а лише дублює прикордонний контекст.

## Частина 5 — Гібридний пошук

Гібридний пошук виконується скриптом `06_hybrid_search.py`:

```bash
.venv/bin/python scripts/06_hybrid_search.py
```

### Параметри

- локальний BM25-індекс (`rank_bm25.BM25Okapi`) побудований за заголовком і анотацією всіх 10 000 статей корпусу;
- векторний пошук виконується в Pinecone-індексі `arxiv-papers` (модель `allenai/specter2_base`, метрика cosine);
- обидва джерела повертають top_k=10, у виводі показано топ-5 кожного джерела;
- Reciprocal Rank Fusion: `RRF(d) = Σ 1 / (k + rank_i(d))` за 1-based рангами в кожному джерельному списку; документ, відсутній в одному зі списків, дає 0 для відповідного доданку;
- основний прогін використовує k=60; порівняльний прогін перераховує ті самі два джерельні списки з k=1, без додаткових запитів до Pinecone;
- три фіксовані запити: точний термін, ім'я автора, перефразування без явних термінів.

### Покриття точних термінів (BM25)

Частоти документів, що містять точний токен запиту (виміряно на тому самому корпусі `title + abstract`, який використовує BM25, регістронезалежно):

- `BERT fine-tuning` → `bert`: 0, `fine`: 78, `tuning`: 49;
- `Yann LeCun convolutional networks` → `yann`: 0, `lecun`: 0, `convolutional`: 3, `networks`: 236;
- `making computers understand human emotions from text` → `making`: 130, `computers`: 14, `understand`: 102, `human`: 39, `emotions`: 0, `from`: 3748, `text`: 29.

Токени `bert`, `yann`, `lecun` і `emotions` не зустрічаються в корпусі як окремі слова жодного разу (частота 0); за іншими токенами цих запитів BM25 усе одно обчислює ненульові оцінки й формує видачу.

### Результати пошуку

```
Токени запиту 'BERT fine-tuning': частоти документів {'bert': 0, 'fine': 78, 'tuning': 49}
Токени запиту 'Yann LeCun convolutional networks': частоти документів {'yann': 0, 'lecun': 0, 'convolutional': 3, 'networks': 236}
Токени запиту 'making computers understand human emotions from text': частоти документів {'making': 130, 'computers': 14, 'understand': 102, 'human': 39, 'emotions': 0, 'from': 3748, 'text': 29}

=== BM25 топ-5: "BERT fine-tuning" ===
1. paper_6243 | BM25=19.1578 | A New Measure of Fine Tuning | hep-ph | 2007 | The solution to fine tuning is one of the principal motivations for Beyond the Standard Model (BSM) Studies. However constraints on new physics indicate that ma…
2. paper_8389 | BM25=17.4729 | The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak   Constraints and the Largest LEP Higgs Event Excess | hep-ph | 2007 | We present an extended study of how the Next to Minimal Supersymmetric Model easily avoids fine-tuning in electroweak symmetry breaking for a SM-like light Higg…
3. paper_6984 | BM25=16.7497 | Fine-Tuning in Brane-antibrane Inflation | hep-th | 2007 | I give a brief overview of brane-antibrane inflation, with emphasis on the problems of tuning to get a flat potential in the KKLMMT framework, and recent work o…
4. paper_8717 | BM25=13.4443 | Natural SUSY Dark Matter: A Window on the GUT Scale | hep-ph | 2007 | One of the key motivations for supersymmetry is that it provides a natural candidate for dark matter. For a long time the density of this candidate particle fel…
5. paper_3118 | BM25=12.4722 | Stability and hierarchy problems in string inspired braneworld scenarios | hep-th | 2007 | We generalise the RS braneworld model by taking into account a general stringy bulk containing the scalar dilaton field and the two-form Kalb-Ramond field, apar…

=== Векторний топ-5: "BERT fine-tuning" ===
1. paper_6406 | cosine=0.8645 | Misere quotients for impartial games: Supplementary material | math.CO | 2007 | We provide supplementary appendices to the paper Misere quotients for impartial games. These include detailed solutions to many of the octal games discussed in…
2. paper_2535 | cosine=0.8533 | Introduction to Phase Transitions in Random Optimization Problems | cond-mat.stat-mech | 2007 | Notes of the lectures delivered in Les Houches during the Summer School on Complex Systems (July 2006).
3. paper_6795 | cosine=0.8500 | Abstract Convexity and Cone-Vexing Abstractions | math.FA | 2007 | This talk is a write-up on some origins of abstract convexity and afew vexing limitations on the range of abstraction in convexity.
4. paper_8935 | cosine=0.8481 | The Compositions of the Differential Operations and Gateaux Directional   Derivative | math.CO | 2007 | In this paper we determine the number of the meaningful compositions of higher order of the differential operations and Gateaux directional derivative.
5. paper_4441 | cosine=0.8473 | Experimental local realism tests without fair sampling assumption | quant-ph | 2007 | Following the theoretical suggestion of Ref. [1,2], we present experimental results addressed to test restricted families of local realistic models, but without…

=== Гібридний RRF топ-5 (k=60): "BERT fine-tuning" ===
1. paper_6243 | RRF=0.016393 | bm25_rank=1 | vector_rank=— | A New Measure of Fine Tuning | hep-ph | 2007 | The solution to fine tuning is one of the principal motivations for Beyond the Standard Model (BSM) Studies. However constraints on new physics indicate that ma…
2. paper_6406 | RRF=0.016393 | bm25_rank=— | vector_rank=1 | Misere quotients for impartial games: Supplementary material | math.CO | 2007 | We provide supplementary appendices to the paper Misere quotients for impartial games. These include detailed solutions to many of the octal games discussed in…
3. paper_2535 | RRF=0.016129 | bm25_rank=— | vector_rank=2 | Introduction to Phase Transitions in Random Optimization Problems | cond-mat.stat-mech | 2007 | Notes of the lectures delivered in Les Houches during the Summer School on Complex Systems (July 2006).
4. paper_8389 | RRF=0.016129 | bm25_rank=2 | vector_rank=— | The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak   Constraints and the Largest LEP Higgs Event Excess | hep-ph | 2007 | We present an extended study of how the Next to Minimal Supersymmetric Model easily avoids fine-tuning in electroweak symmetry breaking for a SM-like light Higg…
5. paper_6795 | RRF=0.015873 | bm25_rank=— | vector_rank=3 | Abstract Convexity and Cone-Vexing Abstractions | math.FA | 2007 | This talk is a write-up on some origins of abstract convexity and afew vexing limitations on the range of abstraction in convexity.

=== Порівняння RRF k=1: "BERT fine-tuning" ===
1. paper_6243 | RRF=0.500000 | bm25_rank=1 | vector_rank=— | A New Measure of Fine Tuning | hep-ph | 2007 | The solution to fine tuning is one of the principal motivations for Beyond the Standard Model (BSM) Studies. However constraints on new physics indicate that ma…
2. paper_6406 | RRF=0.500000 | bm25_rank=— | vector_rank=1 | Misere quotients for impartial games: Supplementary material | math.CO | 2007 | We provide supplementary appendices to the paper Misere quotients for impartial games. These include detailed solutions to many of the octal games discussed in…
3. paper_2535 | RRF=0.333333 | bm25_rank=— | vector_rank=2 | Introduction to Phase Transitions in Random Optimization Problems | cond-mat.stat-mech | 2007 | Notes of the lectures delivered in Les Houches during the Summer School on Complex Systems (July 2006).
4. paper_8389 | RRF=0.333333 | bm25_rank=2 | vector_rank=— | The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak   Constraints and the Largest LEP Higgs Event Excess | hep-ph | 2007 | We present an extended study of how the Next to Minimal Supersymmetric Model easily avoids fine-tuning in electroweak symmetry breaking for a SM-like light Higg…
5. paper_6795 | RRF=0.250000 | bm25_rank=— | vector_rank=3 | Abstract Convexity and Cone-Vexing Abstractions | math.FA | 2007 | This talk is a write-up on some origins of abstract convexity and afew vexing limitations on the range of abstraction in convexity.

=== BM25 топ-5: "Yann LeCun convolutional networks" ===
1. paper_281 | BM25=13.5157 | On Punctured Pragmatic Space-Time Codes in Block Fading Channel | cs.IT | 2007 | This paper considers the use of punctured convolutional codes to obtain pragmatic space-time trellis codes over block-fading channel. We show that good performa…
2. paper_1410 | BM25=13.1881 | Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary   Codes | cs.IT | 2007 | Most design approaches for trellis-coded quantization take advantage of the duality of trellis-coded quantization with trellis-coded modulation, and use the sam…
3. paper_1848 | BM25=8.1064 | Response of degree-correlated scale-free networks to stimuli | cond-mat.dis-nn | 2007 | The response of degree-correlated scale-free attractor networks to stimuli is studied. We show that degree-correlated scale-free networks are robust to random s…
4. paper_1143 | BM25=7.9682 | Optimization in Gradient Networks | cond-mat.stat-mech | 2007 | Gradient networks can be used to model the dominant structure of complex networks. Previous works have focused on random gradient networks. Here we study gradie…
5. paper_391 | BM25=7.7733 | Simulation of Robustness against Lesions of Cortical Networks | q-bio.NC | 2007 | Structure entails function and thus a structural description of the brain will help to understand its function and may provide insights into many properties of…

=== Векторний топ-5: "Yann LeCun convolutional networks" ===
1. paper_4213 | cosine=0.8479 | Multilayer Perceptron with Functional Inputs: an Inverse Regression   Approach | math.ST | 2007 | Functional data analysis is a growing research field as more and more practical applications involve functional data. In this paper, we focus on the problem of…
2. paper_4821 | cosine=0.8431 | The Netsukuku network topology | cs.NI | 2007 | In this document, we describe the fractal structure of the Netsukuku topology. Moreover, we show how it is possible to use the QSPN v2 on the high levels of the…
3. paper_8935 | cosine=0.8429 | The Compositions of the Differential Operations and Gateaux Directional   Derivative | math.CO | 2007 | In this paper we determine the number of the meaningful compositions of higher order of the differential operations and Gateaux directional derivative.
4. paper_610 | cosine=0.8346 | Modeling the field of laser welding melt pool by RBFNN | physics.comp-ph | 2007 | Efficient control of a laser welding process requires the reliable prediction of process behavior. A statistical method of field modeling, based on normalized R…
5. paper_7372 | cosine=0.8314 | Adaptive classification of temporal signals in fixed-weights recurrent   neural networks: an existence proof | math.OC | 2007 | We address the important theoretical question why a recurrent neural network with fixed weights can adaptively classify time-varied signals in the presence of a…

=== Гібридний RRF топ-5 (k=60): "Yann LeCun convolutional networks" ===
1. paper_1143 | RRF=0.030777 | bm25_rank=4 | vector_rank=6 | Optimization in Gradient Networks | cond-mat.stat-mech | 2007 | Gradient networks can be used to model the dominant structure of complex networks. Previous works have focused on random gradient networks. Here we study gradie…
2. paper_281 | RRF=0.016393 | bm25_rank=1 | vector_rank=— | On Punctured Pragmatic Space-Time Codes in Block Fading Channel | cs.IT | 2007 | This paper considers the use of punctured convolutional codes to obtain pragmatic space-time trellis codes over block-fading channel. We show that good performa…
3. paper_4213 | RRF=0.016393 | bm25_rank=— | vector_rank=1 | Multilayer Perceptron with Functional Inputs: an Inverse Regression   Approach | math.ST | 2007 | Functional data analysis is a growing research field as more and more practical applications involve functional data. In this paper, we focus on the problem of…
4. paper_1410 | RRF=0.016129 | bm25_rank=2 | vector_rank=— | Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary   Codes | cs.IT | 2007 | Most design approaches for trellis-coded quantization take advantage of the duality of trellis-coded quantization with trellis-coded modulation, and use the sam…
5. paper_4821 | RRF=0.016129 | bm25_rank=— | vector_rank=2 | The Netsukuku network topology | cs.NI | 2007 | In this document, we describe the fractal structure of the Netsukuku topology. Moreover, we show how it is possible to use the QSPN v2 on the high levels of the…

=== Порівняння RRF k=1: "Yann LeCun convolutional networks" ===
1. paper_281 | RRF=0.500000 | bm25_rank=1 | vector_rank=— | On Punctured Pragmatic Space-Time Codes in Block Fading Channel | cs.IT | 2007 | This paper considers the use of punctured convolutional codes to obtain pragmatic space-time trellis codes over block-fading channel. We show that good performa…
2. paper_4213 | RRF=0.500000 | bm25_rank=— | vector_rank=1 | Multilayer Perceptron with Functional Inputs: an Inverse Regression   Approach | math.ST | 2007 | Functional data analysis is a growing research field as more and more practical applications involve functional data. In this paper, we focus on the problem of…
3. paper_1143 | RRF=0.342857 | bm25_rank=4 | vector_rank=6 | Optimization in Gradient Networks | cond-mat.stat-mech | 2007 | Gradient networks can be used to model the dominant structure of complex networks. Previous works have focused on random gradient networks. Here we study gradie…
4. paper_1410 | RRF=0.333333 | bm25_rank=2 | vector_rank=— | Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary   Codes | cs.IT | 2007 | Most design approaches for trellis-coded quantization take advantage of the duality of trellis-coded quantization with trellis-coded modulation, and use the sam…
5. paper_4821 | RRF=0.333333 | bm25_rank=— | vector_rank=2 | The Netsukuku network topology | cs.NI | 2007 | In this document, we describe the fractal structure of the Netsukuku topology. Moreover, we show how it is possible to use the QSPN v2 on the high levels of the…

=== BM25 топ-5: "making computers understand human emotions from text" ===
1. paper_3664 | BM25=21.9001 | On the Development of Text Input Method - Lessons Learned | cs.CL | 2007 | Intelligent Input Methods (IM) are essential for making text entries in many East Asian scripts, but their application to other languages has not been fully exp…
2. paper_3661 | BM25=17.0993 | An Automated Evaluation Metric for Chinese Text Entry | cs.HC | 2007 | In this paper, we propose an automated evaluation metric for text entry. We also consider possible improvements to existing text entry evaluation metrics, such…
3. paper_7897 | BM25=16.7460 | Towards Understanding the Origin of Genetic Languages | q-bio.GN | 2007 | Molecular biology is a nanotechnology that works--it has worked for billions of years and in an amazing variety of circumstances. At its core is a system for ac…
4. paper_7321 | BM25=12.1976 | Detecting anchoring in financial markets | q-fin.TR | 2007 | Anchoring is a term used in psychology to describe the common human tendency to rely too heavily (anchor) on one piece of information when making decisions. A t…
5. paper_3710 | BM25=11.8887 | Maximal C*-algebras of quotients and injective envelopes of C*-algebras | math.OA | 2007 | A new C*-enlargement of a C*-algebra $A$ nested between the local multiplier algebra $M_{\text{loc}}(A)$ of $A$ and its injective envelope $I(A)$ is introduced.…

=== Векторний топ-5: "making computers understand human emotions from text" ===
1. paper_4893 | cosine=0.8287 | Opinion Dynamics and Sociophysics | physics.soc-ph | 2007 | No abstract given. Contents: I. Definition and Introduction II. Schelling Model III. Opinion Dynamics IV. Languages, Hierarchies and Football V. Future Directio…
2. paper_3664 | cosine=0.8228 | On the Development of Text Input Method - Lessons Learned | cs.CL | 2007 | Intelligent Input Methods (IM) are essential for making text entries in many East Asian scripts, but their application to other languages has not been fully exp…
3. paper_5681 | cosine=0.8092 | Extracting the hierarchical organization of complex systems | physics.soc-ph | 2007 | Extracting understanding from the growing ``sea'' of biological and socio-economic data is one of the most pressing scientific challenges facing us. Here, we in…
4. paper_1157 | cosine=0.8028 | Novelty and Collective Attention | cs.CY | 2007 | The subject of collective attention is central to an information age where millions of people are inundated with daily messages. It is thus of interest to under…
5. paper_2541 | cosine=0.8021 | Narratives within immersive technologies | cs.HC | 2007 | The main goal of this project is to research technical advances in order to enhance the possibility to develop narratives within immersive mediated environments…

=== Гібридний RRF топ-5 (k=60): "making computers understand human emotions from text" ===
1. paper_3664 | RRF=0.032522 | bm25_rank=1 | vector_rank=2 | On the Development of Text Input Method - Lessons Learned | cs.CL | 2007 | Intelligent Input Methods (IM) are essential for making text entries in many East Asian scripts, but their application to other languages has not been fully exp…
2. paper_4893 | RRF=0.016393 | bm25_rank=— | vector_rank=1 | Opinion Dynamics and Sociophysics | physics.soc-ph | 2007 | No abstract given. Contents: I. Definition and Introduction II. Schelling Model III. Opinion Dynamics IV. Languages, Hierarchies and Football V. Future Directio…
3. paper_3661 | RRF=0.016129 | bm25_rank=2 | vector_rank=— | An Automated Evaluation Metric for Chinese Text Entry | cs.HC | 2007 | In this paper, we propose an automated evaluation metric for text entry. We also consider possible improvements to existing text entry evaluation metrics, such…
4. paper_5681 | RRF=0.015873 | bm25_rank=— | vector_rank=3 | Extracting the hierarchical organization of complex systems | physics.soc-ph | 2007 | Extracting understanding from the growing ``sea'' of biological and socio-economic data is one of the most pressing scientific challenges facing us. Here, we in…
5. paper_7897 | RRF=0.015873 | bm25_rank=3 | vector_rank=— | Towards Understanding the Origin of Genetic Languages | q-bio.GN | 2007 | Molecular biology is a nanotechnology that works--it has worked for billions of years and in an amazing variety of circumstances. At its core is a system for ac…

=== Порівняння RRF k=1: "making computers understand human emotions from text" ===
1. paper_3664 | RRF=0.833333 | bm25_rank=1 | vector_rank=2 | On the Development of Text Input Method - Lessons Learned | cs.CL | 2007 | Intelligent Input Methods (IM) are essential for making text entries in many East Asian scripts, but their application to other languages has not been fully exp…
2. paper_4893 | RRF=0.500000 | bm25_rank=— | vector_rank=1 | Opinion Dynamics and Sociophysics | physics.soc-ph | 2007 | No abstract given. Contents: I. Definition and Introduction II. Schelling Model III. Opinion Dynamics IV. Languages, Hierarchies and Football V. Future Directio…
3. paper_3661 | RRF=0.333333 | bm25_rank=2 | vector_rank=— | An Automated Evaluation Metric for Chinese Text Entry | cs.HC | 2007 | In this paper, we propose an automated evaluation metric for text entry. We also consider possible improvements to existing text entry evaluation metrics, such…
4. paper_5681 | RRF=0.250000 | bm25_rank=— | vector_rank=3 | Extracting the hierarchical organization of complex systems | physics.soc-ph | 2007 | Extracting understanding from the growing ``sea'' of biological and socio-economic data is one of the most pressing scientific challenges facing us. Here, we in…
5. paper_7897 | RRF=0.250000 | bm25_rank=3 | vector_rank=— | Towards Understanding the Origin of Genetic Languages | q-bio.GN | 2007 | Molecular biology is a nanotechnology that works--it has worked for billions of years and in an amazing variety of circumstances. At its core is a system for ac…
```

### Порівняльна таблиця (3 запити × 3 методи)

Кожна клітинка — впорядкований топ-5 id (за спаданням score того методу).

| Запит | BM25 топ-5 | Векторний топ-5 | Гібридний RRF (k=60) топ-5 |
|---|---|---|---|
| `BERT fine-tuning` | paper_6243, paper_8389, paper_6984, paper_8717, paper_3118 | paper_6406, paper_2535, paper_6795, paper_8935, paper_4441 | paper_6243, paper_6406, paper_2535, paper_8389, paper_6795 |
| `Yann LeCun convolutional networks` | paper_281, paper_1410, paper_1848, paper_1143, paper_391 | paper_4213, paper_4821, paper_8935, paper_610, paper_7372 | paper_1143, paper_281, paper_4213, paper_1410, paper_4821 |
| `making computers understand human emotions from text` | paper_3664, paper_3661, paper_7897, paper_7321, paper_3710 | paper_4893, paper_3664, paper_5681, paper_1157, paper_2541 | paper_3664, paper_4893, paper_3661, paper_5681, paper_7897 |

### Порівняння k=60 vs k=1

| Запит | RRF k=60 топ-5 (порядок id) | RRF k=1 топ-5 (порядок id) |
|---|---|---|
| `BERT fine-tuning` | paper_6243, paper_6406, paper_2535, paper_8389, paper_6795 | paper_6243, paper_6406, paper_2535, paper_8389, paper_6795 |
| `Yann LeCun convolutional networks` | paper_1143, paper_281, paper_4213, paper_1410, paper_4821 | paper_281, paper_4213, paper_1143, paper_1410, paper_4821 |
| `making computers understand human emotions from text` | paper_3664, paper_4893, paper_3661, paper_5681, paper_7897 | paper_3664, paper_4893, paper_3661, paper_5681, paper_7897 |

Для запитів `BERT fine-tuning` і `making computers understand human emotions from text` порядок топ-5 не змінюється між k=60 і k=1. Для запиту `Yann LeCun convolutional networks` порядок змінюється: `paper_1143` (rank 4 у BM25 і rank 6 у векторному списку) очолює видачу при k=60, але опускається на 3-тю позицію при k=1, поступаючись `paper_281` і `paper_4213` (кожен — rank 1 лише в одному зі списків).

### Висновки щодо гібридного пошуку

1. **Який метод дав кращий результат і чому?**

   Однозначного переможця на всіх трьох запитах немає — багато що впирається в саму вибірку: усі 10 000 статей датовані 2007 роком, а точних токенів `bert`, `yann`, `lecun`, `emotions` у корпусі взагалі немає. Для `BERT fine-tuning` кращим виявився BM25: хоча слова `bert` немає, токени `fine` (78 документів) і `tuning` (49) є, тож у топ-5 потрапили статті саме про fine-tuning (нехай і у фізиці частинок, а не в NLP), тоді як векторний топ-5 зібрав тематично значно слабший набір — комбінаторні ігри, опуклість, квантові експерименти. Для `Yann LeCun convolutional networks` жоден метод у принципі не міг знайти статтю за ім'ям, бо `yann` і `lecun` відсутні; BM25 зачепився за `convolutional` у значенні згорткових кодів із теорії інформації та за загальне слово `networks`, а векторний список принаймні містить кілька робіт про нейронні мережі (багатошаровий перцептрон, RBF-мережі, рекурентні мережі), тобто тематично трохи ближчий до задуму запиту. Для запиту про розуміння емоцій найпереконливіше виглядає гібрид: `paper_3664` має rank 1 у BM25 і rank 2 у векторному пошуку, і саме документ, на якому зійшлися обидва методи, гібрид поставив першим — це виглядає обґрунтованіше, ніж кожен список окремо (BM25 витягнув навіть C*-алгебри через випадковий збіг слів, а векторний — соціофізику). Обережне загальне правило з цих прикладів: коли ключові слова запиту реально є в текстах, сильніший BM25; коли точних термінів немає, векторний пошук хоча б дає тематичних сусідів; а гібрид найкорисніший тоді, коли обидва методи незалежно вказують на той самий документ.

2. **Чи є документи в гібридному топ-5, яких немає в топ-5 окремих методів?**

   У нашому прогоні — ні: для кожного з трьох запитів кожен документ гібридного топ-5 уже присутній принаймні в одному з показаних топ-5 (BM25 або векторному), тобто «нового» документа, якого не видно в жодному з окремих списків, гібрид не додав. Але в іншому прогоні такий документ цілком міг би з'явитися: RRF об'єднує топ-10 кожного методу, а в README показано лише топ-5 кожного окремого списку. Документ, який стоїть, скажімо, на 6–8 позиціях в обох списках, у жодному видимому топ-5 не потрапить, але сумарний RRF-бал із двох джерел може підняти його в гібридний топ-5 — і тоді він виглядатиме «новим» відносно показаних списків.

3. **Як зміна параметра k в RRF впливає на видачу?**

   Для `BERT fine-tuning` і запиту про емоції зміна k ні на що не вплинула — порядок топ-5 однаковий при k=60 і k=1. Різниця видна лише на `Yann LeCun convolutional networks`: при k=60 першим став `paper_1143`, який є в обох списках (bm25_rank=4, vector_rank=6) і набирає 1/(60+4)+1/(60+6)=0.030777, тоді як лідер лише одного списку отримує 1/(60+1)=0.016393; при k=1 той самий `paper_1143` зі score 1/(1+4)+1/(1+6)=0.342857 опускається на третю позицію, бо односписковий rank 1 тепер дає 1/(1+1)=0.5, і перші два місця займають `paper_281` та `paper_4213`. Простими словами: мале k різко винагороджує найвищі позиції окремих списків (перше місце «коштує» дуже дорого), а велике k згладжує різницю між рангами, і тоді вперед виходить документ, присутній в обох списках, навіть якщо ніде не перший. У нашій видачі k=60 краще підкреслив саме такий «консенсусний» випадок, але це висновок про цей конкретний прогін, а не універсальне правило про те, який k завжди кращий.

## Частина 6 — Аналіз і висновки

### 1. Семантичний пошук проти BM25

Порівнюючи семантичний пошук із BM25 на наших запитах, я побачив, що вони помиляються по-різному. Коли в запиті є точні слова, які реально трапляються в текстах, виграє BM25: для `BERT fine-tuning` він за токенами `fine` і `tuning` знайшов статті саме про fine-tuning, тоді як dense-vector топ-5 зібрав тематично випадкові роботи. Коли ж точних термінів у корпусі немає, краще тримається семантика: для `Yann LeCun convolutional networks` імена `yann`/`lecun` у вибірці відсутні, і BM25 зачепився за `convolutional` у значенні згорткових кодів та за загальне слово `networks`, а векторний пошук принаймні повернув кілька робіт про нейронні мережі. Але семантика не всесильна: запит `teaching machines to recognize objects in pictures` показав, що embedding не може витягнути тематику, якої в невеликій нерепрезентативній вибірці просто немає, а фільтр `cs.LG` підвищив галузеву точність, проте не створив RL-статей, яких у даних не було. Тож моє правило таке: для запитів із точними термінами, ідентифікаторами чи іменами надійніший BM25, для перефразованих і концептуальних запитів — семантичний пошук, але обидва методи впираються в покриття корпусу: жоден не знайде те, чого в даних немає.

### 2. Вплив розміру чанка

Розмір чанка — це компроміс між точністю локалізації та повнотою контексту. Якщо різати дуже дрібно, по 10–15 слів, кожен фрагмент майже не має контексту: думки обриваються посередині, embedding стає неоднозначним, а кількість chunks, векторів, обсяг storage і число кандидатів на запит різко зростають — хоча інколи така дрібна нарізка корисна, бо точно вказує на місце збігу. Якщо ж брати 500+ слів, один вектор змішує кілька тем і «розмиває» сигнал, текст може перевищити token limit моделі й обрізатися, а видача гірше локалізує відповідь, хоч chunks і менше. У нашій роботі стеля була 150 слів із фіксованим overlap 30, semantic-чанки зберігали цілі речення, і фактичний максимум становив 369 model tokens при ліміті 512 — тобто жоден фрагмент не обрізався. Але я не вважаю 150 слів універсальним оптимумом: правильний розмір залежить від token limit моделі, структури документів, гранулярності запитів, бажаного recall, затримки та вартості зберігання, і його варто підбирати на власному наборі запитів із відомими релевантними відповідями.

### 3. Euclidean проти cosine для нормалізованих векторів

Для нормалізованих векторів різниці в порядку сусідів між euclidean і cosine насправді немає, і це видно з простої алгебри: `||a - b||² = ||a||² + ||b||² - 2(a·b)`. Якщо обидва вектори одиничної довжини (`||a|| = ||b|| = 1`), а `a·b = cos(θ)`, то `||a - b||² = 2 - 2cos(θ)`. Тобто L2-відстань — це монотонна функція від косинусної подібності: чим більший cosine, тим менша відстань, тому мінімізація euclidean дає той самий порядок найближчих сусідів, що й максимізація cosine (з точністю до ties і числових похибок). Отже, у нашому випадку перемикання метрики на euclidean теоретично не «зламало» б релевантність. Реальний компроміс в іншому: самі числа й напрям score відрізняються (у cosine «краще» означає більше, у відстані — менше, і діапазони інші), тому всі пороги відсіювання й інтерпретацію скорів довелося б переналаштовувати. І головне застереження: ця еквівалентність тримається лише на нормалізації — для векторів довільної довжини euclidean починає враховувати ще й норму вектора, і результати з cosine уже розходяться.

### 4. Pinecone Starter і масштабування до 10 мільйонів статей

Наша задача з 10 000 статей вмістилася у Starter: ми тримали три serverless-індекси в AWS `us-east-1`. Водночас під час завантаження довелося врахувати batch/payload-ліміти на upsert і затримку eventual consistency, коли лічильники індексу оновлювалися не одразу після запису. Квоти кількості індексів і storage не були вичерпані: використано три індекси з п'яти, а самі 10 000 float32-векторів на 768 вимірів займають приблизно 30,72 MB до metadata та накладних витрат — значно менше за 2 GB. Станом на 2026-07-14 Starter дає 1 project, до 5 serverless-індексів, 2 GB сумарного storage, до 100 namespaces на індекс, регіон лише AWS `us-east-1`, 1M read units і 2M write units на місяць, 100 query requests/s на namespace ([офіційні ліміти Pinecone](https://docs.pinecone.io/reference/api/database-limits)).

Для 10 мільйонів статей Starter уже не підходить чисто арифметично: самі float32-вектори на 768 вимірів займають `10 000 000 × 768 × 4 ≈ 30,72 GB` — у понад п'ятнадцять разів більше за 2 GB, ще до ID, metadata та накладних витрат індексу. Тому я б будував таку систему інакше: перейшов щонайменше на Standard/Enterprise; embeddings генерував пакетно з checkpointing, щоб збій не змушував рахувати все заново; повні тексти й Parquet тримав як source of truth в object storage, а в Pinecone зберігав лише вектор, стабільний ID і мінімально потрібну filter-metadata; первинне завантаження 10M records виконував через asynchronous import із Parquet в object storage (Pinecone прямо рекомендує import для 10M+ records, він доступний на Standard/Enterprise: [Data ingestion overview](https://docs.pinecone.io/guides/index-data/data-ingestion-overview)), а batch upsert залишив для подальших інкрементальних оновлень; дані розбив на осмислені namespaces чи metadata-розділи, наприклад за предметною областю, заміряв latency/recall/cost і додав retry/backoff та моніторинг.

Для поєднання лексичного й семантичного пошуку я б обрав [Pinecone-native hybrid](https://docs.pinecone.io/guides/search/hybrid-search) із dense і sparse векторами в одному індексі: одна система зберігання, немає синхронізації ID між двома сховищами й менша операційна складність. Окремий lexical-рушій плюс Pinecone із RRF-злиттям — як у нашій навчальній реалізації — має сенс лише тоді, коли справді потрібно незалежно налаштовувати BM25 і dense-ранжування, бо платиш за це двома сховищами та їх синхронізацією.
