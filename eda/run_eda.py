"""Comprehensive EDA для Video-RAG хакатона.

Генерирует:
  - eda/figures/*.png   — все графики
  - eda/REPORT.md       — текстовый отчёт с инсайтами

Запуск:
    uv run python eda/run_eda.py
"""

from __future__ import annotations

import pickle
import re
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

mpl.use("Agg")

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "video-rag"
FIG = ROOT / "eda" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ── style ──────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=0.95)
PALETTE = sns.color_palette("tab20", 27)
DPI = 150

report_lines: list[str] = []


def section(title: str) -> None:
    report_lines.append(f"\n## {title}\n")


def note(text: str) -> None:
    report_lines.append(text)


def save(fig: plt.Figure, name: str) -> None:
    path = FIG / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    note(f"![{name}](figures/{name}.png)\n")


# ── helpers ────────────────────────────────────────────────────────────────────
def stem(video_path: str) -> str:
    return re.sub(r"^.*/", "", str(video_path)).rsplit(".", 1)[0]


def detect_lang(text: str) -> str:
    ru = len(re.findall(r"[а-яА-ЯёЁ]", str(text)))
    en = len(re.findall(r"[a-zA-Z]", str(text)))
    if ru > en:
        return "ru"
    if en > ru:
        return "en"
    return "mixed"


VISUAL_KW = re.compile(
    r"(?i)\b(show|demonstrat|visual|see|look|appear|display|watch|observ|"
    r"scene|image|picture|color|colour|shape|gesture|movement|move|hand|body|"
    r"position|posture|face|expression|technique|step|physical|motion|perform|"
    r"dance|draw|sketch|paint|illustrat|finger|wrist|arm|leg|stance|"
    r"видно|показ|выгляд|жест|движен|руки|тело|поза|лицо|нарис|рисов|"
    r"визуал|смотр|наблюд|цвет|форм|пальц|кист|стойк)"
)
AUDIO_KW = re.compile(
    r"(?i)\b(sound|hear|listen|tone|voice|vocal|sing|song|music|note|pitch|"
    r"rhythm|beat|melody|pronounc|accent|speak|speech|say|said|word|phrase|"
    r"language|syllable|letter|intonat|cadence|tempo|"
    r"звук|слыш|слуш|тон|голос|вокал|петь|песн|музык|нот|ритм|бит|"
    r"мелод|произнос|акцент|говор|речь|слов|фраз|язык|слог|букв|интонац)"
)
TEXT_KW = re.compile(
    r"(?i)\b(read|text|written|write|subtitle|caption|title|label|sign|board|"
    r"screen|document|article|character|hieroglyph|script|alphabet|"
    r"текст|надпис|субтитр|подпис|заголов|экран|документ|прочит|написан|"
    r"иерогл|алфавит|символ)"
)

TOPIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "travel-hawaii": re.compile(r"(?i)(hawaii|гавай|oahu|maui|waikiki|aloha|honolulu)"),
    "travel-brazil": re.compile(r"(?i)(brazil|бразил|rio|sao.paulo|сан.паул|carnival|карнавал)"),
    "travel-uae": re.compile(r"(?i)(uae|оаэ|dubai|дубай|emirates|эмират|abu.dhabi|абу.даби)"),
    "travel-usa": re.compile(r"(?i)(usa|сша|americ|америк|new.york|нью.йорк|california|калифорн)"),
    "travel-italy": re.compile(r"(?i)(italy|итал|rome|рим|venice|венец|milan|милан|tuscan|тоскан)"),
    "travel-turkey": re.compile(r"(?i)(turkey|турц|istanbul|стамбул|ankara|анкар|cappadocia|каппадок)"),
    "learn-urdu": re.compile(r"(?i)(urdu|урду)"),
    "learn-arabic": re.compile(r"(?i)(arabic|арабск)"),
    "learn-english": re.compile(
        r"(?i)(english.{0,10}(learn|study|grammar|vocab|lesson)|"
        r"изуч.{0,10}англ|англ.{0,10}(язык|грамматик|слов|урок))"
    ),
    "learn-chinese": re.compile(r"(?i)(chines|китайск|mandarin|мандарин|pinyin|пиньинь|иерогл)"),
    "learn-sketching": re.compile(r"(?i)(sketch|скетч|drawing|рисован|pencil|карандаш)"),
    "learn-vocals": re.compile(r"(?i)(vocal|вокал|singing.{0,10}(technique|lesson)|пение.{0,10}(техник|урок))"),
    "sing-beatbox": re.compile(r"(?i)(beatbox|битбокс)"),
    "sing-opera": re.compile(r"(?i)(opera|опер)"),
    "playing-piano": re.compile(r"(?i)(piano|пианино|фортепиан|клавиш)"),
    "playing-drums": re.compile(r"(?i)(drum|барабан|percussion|ударн)"),
    "playing-guitar": re.compile(r"(?i)(guitar|гитар)"),
    "cooking-tutorials": re.compile(r"(?i)(cook|готов|recipe|рецепт|kitchen|кухн|ingredient|ингредиент|dish|блюд)"),
    "DIY": re.compile(
        r"(?i)(diy|своими.руками|construction|строительств|ремонт|repair|"
        r"foundation|фундамент|woodwork|плотни|miter.saw|stairwell|cabinet)"
    ),
    "first-aid": re.compile(
        r"(?i)(first.aid|первая.помощь|медицин|medical|emergency|экстрен|CPR|injury|травм|wound|рана|tourniquet|жгут)"
    ),
    "sign-language": re.compile(r"(?i)(sign.language|жестов|ASL|asl|deaf|глух)"),
    "hiking-backpacking": re.compile(r"(?i)(hik|поход|backpack|рюкзак|trail|тропа|camp|лагерь|mountain|гор)"),
    "public-speaking": re.compile(
        r"(?i)(public.speak|публичн.{0,10}(выступ|речь)|presentation.{0,10}skill|"
        r"audience|аудитор|speech.{0,10}deliver|ораторск)"
    ),
    "3D-printing": re.compile(r"(?i)(3d.print|3д.печат|filament|филамент|nozzle|сопл|slicer|слайсер)"),
    "news": re.compile(r"(?i)(news|новост|headline|заголов|journalist|журналист|tornado|торнадо)"),
    "soccer-analysis": re.compile(r"(?i)(soccer|football|футбол|goal.{0,5}(scor|kick)|match|матч|tactic|тактик)"),
    "self-defense": re.compile(r"(?i)(self.defense|самооборон|martial|боев|attack|атак|defend|защит)"),
}

STOP_EN = frozenset(
    [
        "what",
        "that",
        "this",
        "with",
        "from",
        "have",
        "when",
        "which",
        "your",
        "about",
        "their",
        "these",
        "there",
        "they",
        "been",
        "were",
        "more",
        "will",
        "than",
        "some",
        "each",
        "into",
        "also",
        "does",
        "most",
        "just",
        "other",
        "after",
        "should",
        "could",
        "would",
        "between",
        "through",
        "during",
        "before",
        "being",
        "under",
        "over",
        "where",
        "those",
        "only",
        "very",
        "many",
        "much",
        "such",
        "then",
        "them",
        "like",
        "well",
        "same",
        "here",
        "back",
        "time",
        "make",
        "made",
        "take",
        "give",
        "know",
        "think",
        "come",
        "find",
        "good",
        "first",
        "last",
        "long",
        "great",
        "little",
        "still",
        "even",
        "both",
        "help",
        "need",
        "keep",
        "want",
        "high",
        "because",
        "might",
        "must",
        "call",
        "around",
        "different",
        "explain",
        "important",
        "specific",
        "particular",
        "understanding",
        "techniques",
        "ensure",
        "achieve",
        "maintain",
        "describe",
        "using",
        "practice",
        "learning",
        "effectively",
        "approach",
        "provide",
        "consider",
        "following",
        "including",
        "example",
    ]
)


def content_words(text: str, min_len: int = 4) -> set[str]:
    words = set(re.findall(rf"[a-zA-Z]{{{min_len},}}", str(text).lower()))
    return words - STOP_EN


def prepare_transcript_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize transcript columns and derive reusable segment statistics."""
    if frame.empty:
        return pd.DataFrame(columns=["video_stem", "start", "end", "text", "seg_duration", "word_count"])

    prepared = frame.copy()
    prepared["video_stem"] = prepared["video_stem"].astype(str)
    prepared["start"] = pd.to_numeric(prepared["start"], errors="coerce").fillna(0.0)
    prepared["end"] = pd.to_numeric(prepared["end"], errors="coerce").fillna(prepared["start"])
    prepared["text"] = prepared["text"].fillna("").astype(str).str.strip()
    prepared = prepared[prepared.text != ""].copy()
    prepared["seg_duration"] = (prepared["end"] - prepared["start"]).clip(lower=0.0)
    prepared["word_count"] = prepared["text"].str.split().str.len()
    return prepared


def load_transcript_bundle(bundle_path: Path) -> pd.DataFrame:
    """Load an organizers-style transcript bundle into a flat DataFrame."""
    rows: list[dict[str, object]] = []
    if not bundle_path.exists():
        return prepare_transcript_frame(pd.DataFrame(columns=["video_stem", "start", "end", "text"]))

    with bundle_path.open("rb") as handle:
        raw_bundle: dict[str, list[dict[str, object]]] = pickle.load(handle)  # noqa: S301

    for media_key, segments in raw_bundle.items():
        match = re.search(r"([0-9a-f]{8})", media_key)
        video_stem = f"video_{match.group(1)}" if match else stem(str(media_key))
        for segment in segments:
            rows.append(
                {
                    "video_stem": video_stem,
                    "start": segment.get("start", 0.0),
                    "end": segment.get("end", 0.0),
                    "text": segment.get("text", ""),
                }
            )

    return prepare_transcript_frame(pd.DataFrame(rows))


def build_text_by_video(frame: pd.DataFrame) -> dict[str, str]:
    """Concatenate transcript text per video for lexical-overlap probes."""
    return {str(video_stem): " ".join(group.text.tolist()).lower() for video_stem, group in frame.groupby("video_stem")}


def build_per_video_stats(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Aggregate transcript statistics per video."""
    if frame.empty:
        return pd.DataFrame(
            columns=[
                f"{prefix}_segments",
                f"{prefix}_total_words",
                f"{prefix}_total_chars",
                f"{prefix}_avg_seg_dur",
            ]
        )

    stats = frame.groupby("video_stem").agg(
        segments=("text", "count"),
        total_words=("word_count", "sum"),
        total_chars=("text", lambda values: values.str.len().sum()),
        avg_seg_dur=("seg_duration", "mean"),
    )
    stats.columns = [f"{prefix}_{column}" for column in stats.columns]
    return stats


def compute_question_overlap_by_topic(transcript_text: dict[str, str], queries: pd.DataFrame) -> pd.DataFrame:
    """Compute question-to-transcript lexical overlap for one ASR source."""
    overlap_rows: list[dict[str, object]] = []
    for _, row in queries.iterrows():
        query_words = content_words(row.question_en)
        if not query_words:
            overlap_rows.append({"topic": row.topic, "question_id": row.question_id, "overlap": 0.0})
            continue
        video_text = transcript_text.get(str(row.video_stem), "")
        hits = sum(1 for word in query_words if word in video_text)
        overlap_rows.append(
            {
                "topic": row.topic,
                "question_id": row.question_id,
                "overlap": hits / len(query_words),
            }
        )
    return pd.DataFrame(overlap_rows)


def compute_alignment_by_fragment(frame: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Measure how much transcript content falls inside each GT fragment."""
    grouped = {str(video_stem): group for video_stem, group in frame.groupby("video_stem")}
    alignment_rows: list[dict[str, object]] = []
    for _, row in gt.iterrows():
        video_segments = grouped.get(str(row.video_stem))
        if video_segments is None or video_segments.empty:
            alignment_rows.append({"topic": row.topic, "duration": row.duration, "words": 0, "segments": 0})
            continue
        overlap_mask = (video_segments.end > row.start) & (video_segments.start < row.end)
        overlapping = video_segments.loc[overlap_mask]
        alignment_rows.append(
            {
                "topic": row.topic,
                "duration": row.duration,
                "words": int(overlapping.word_count.sum()),
                "segments": int(len(overlapping)),
            }
        )
    return pd.DataFrame(alignment_rows)


def summarize_alignment(alignment: pd.DataFrame) -> pd.DataFrame:
    """Aggregate GT-alignment statistics by topic."""
    summary = alignment.groupby("topic").agg(
        mean_words=("words", "mean"),
        mean_segments=("segments", "mean"),
        zero_share=("words", lambda values: (values == 0).mean() * 100),
        total_words=("words", "sum"),
        total_duration=("duration", "sum"),
    )
    summary["words_per_min"] = summary["total_words"] / summary["total_duration"].clip(lower=1.0) * 60
    return summary.drop(columns=["total_words", "total_duration"])


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
print("Loading data …")
train = pd.read_csv(DATA / "train" / "train_qa.csv")
test = pd.read_csv(DATA / "test" / "test.csv")
asr = pd.read_parquet(ROOT / "dataset" / "audio_text_segments.parquet")
ocr = pd.read_parquet(
    ROOT / "dataset" / "ocr_results.parquet",
    columns=["video_id", "start_ms", "end_ms", "text"],
)

asr["video_stem"] = asr.video_file.apply(stem)
asr = prepare_transcript_frame(asr)
whisper = load_transcript_bundle(DATA / "transcripts.pkl")
whisper_large_path = ROOT / "dataset" / "transcripts_large.pkl"
whisper_large = load_transcript_bundle(whisper_large_path)
has_whisper_large = not whisper_large.empty

train["video_stem"] = train.video_file.apply(stem)
train["duration"] = train["end"] - train["start"]

train_q = train.drop_duplicates("question_id").copy()

report_lines.append("# Video-RAG Dataset — Exploratory Data Analysis\n")
note("> Auto-generated report. Figures in `eda/figures/`.\n> Запуск: `uv run python eda/run_eda.py`\n")

# ══════════════════════════════════════════════════════════════════════════════
#  1. ОБЩАЯ СТАТИСТИКА
# ══════════════════════════════════════════════════════════════════════════════
section("1. Общая статистика датасета")

note(
    f"| Параметр | Значение |\n"
    f"|---|---|\n"
    f"| Train строк | {len(train)} |\n"
    f"| Уникальных вопросов (train) | {train.question_id.nunique()} |\n"
    f"| Уникальных фрагментов (train) | {train.fragment_id.nunique()} |\n"
    f"| Топиков | {train.topic.nunique()} |\n"
    f"| Видео (train) | {train.video_file.nunique()} |\n"
    f"| Test запросов | {len(test)} |\n"
    f"| ASR сегментов | {len(asr)} |\n"
    f"| OCR записей | {len(ocr)} |\n" + (f"| WhisperX Large сегментов | {len(whisper_large)} |\n" if has_whisper_large else "")
)

# ══════════════════════════════════════════════════════════════════════════════
#  2. РАСПРЕДЕЛЕНИЕ ПО ТОПИКАМ
# ══════════════════════════════════════════════════════════════════════════════
section("2. Распределение вопросов и фрагментов по топикам")

topic_stats = (
    train.groupby("topic")
    .agg(
        fragments=("fragment_id", "count"),
        questions=("question_id", "nunique"),
        videos=("video_file", "nunique"),
        avg_dur=("duration", "mean"),
    )
    .sort_values("fragments", ascending=True)
)

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# 2a — fragments + questions
ax = axes[0]
y = range(len(topic_stats))
ax.barh(y, topic_stats.fragments, color=sns.color_palette("Blues_d", len(topic_stats)), label="fragments")
ax.barh(y, topic_stats.questions, color="coral", alpha=0.8, label="unique questions")
ax.set_yticks(y)
ax.set_yticklabels(topic_stats.index, fontsize=9)
ax.set_xlabel("Count")
ax.set_title("Fragments & unique questions per topic")
ax.legend()

# 2b — videos per topic
ax = axes[1]
ax.barh(y, topic_stats.videos, color=sns.color_palette("Greens_d", len(topic_stats)))
ax.set_yticks(y)
ax.set_yticklabels(topic_stats.index, fontsize=9)
ax.set_xlabel("Video count")
ax.set_title("Videos per topic")

fig.tight_layout()
save(fig, "01_topic_distribution")

note(
    "**Инсайт**: Сильный дисбаланс — `learn-urdu` имеет 175 вопросов / 354 фрагмента, "
    'а `self-defense` всего 9/13. Это означает, что для "длинных" топиков retrieval '
    'может использовать topic scoping, а для "коротких" — каждая ошибка стоит дорого.\n'
)

# ══════════════════════════════════════════════════════════════════════════════
#  3. FRAGMENTS PER QUESTION
# ══════════════════════════════════════════════════════════════════════════════
section("3. Количество фрагментов на вопрос")

fpq = (
    train.groupby("question_id")
    .agg(
        n_frags=("fragment_id", "count"),
        n_videos=("video_file", "nunique"),
        topic=("topic", "first"),
    )
    .reset_index()
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
fpq.n_frags.clip(upper=10).value_counts().sort_index().plot.bar(ax=ax, color="steelblue")
ax.set_xlabel("Fragments per question (clipped at 10)")
ax.set_ylabel("Number of questions")
ax.set_title("Distribution of fragments per question")

ax = axes[1]
topic_fpq = fpq.groupby("topic").n_frags.mean().sort_values()
topic_fpq.plot.barh(ax=ax, color="teal")
ax.set_xlabel("Mean fragments / question")
ax.set_title("Avg fragments per question by topic")

fig.tight_layout()
save(fig, "02_fragments_per_question")

multi_video = fpq[fpq.n_videos > 1]
note(
    f"- Среднее: **{fpq.n_frags.mean():.2f}**, медиана: **{fpq.n_frags.median():.0f}**, макс: **{fpq.n_frags.max()}**\n"
    f"- Вопросов с ответами в нескольких видео: **{len(multi_video)}** ({len(multi_video) / len(fpq) * 100:.1f}%)\n"
    f"- `travel-brazil` и `travel-hawaii` лидируют (4.2–4.3 фрагмента/вопрос) — "
    f"широкие вопросы покрываются множеством видео\n"
    f"- `learn-chinese` (1.16) — почти 1:1, узко-специфичные вопросы\n"
)

note(
    "**Вывод для retrieval**: для топиков с высоким avg fragments вопрос скорее всего "
    "найдёт **хоть какое-то** релевантное видео (VR@K проще). "
    "Для топиков с ~1 фрагментом на вопрос каждый промах критичен.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  4. ДЛИТЕЛЬНОСТЬ ФРАГМЕНТОВ
# ══════════════════════════════════════════════════════════════════════════════
section("4. Длительность ground-truth фрагментов")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
train.duration.clip(upper=300).hist(bins=60, ax=ax, color="slategray", edgecolor="white")
ax.axvline(train.duration.median(), color="red", ls="--", label=f"median={train.duration.median():.0f}s")
ax.axvline(60, color="orange", ls="--", label="window=60s (v5)")
ax.set_xlabel("Duration (seconds, clipped at 300)")
ax.set_ylabel("Count")
ax.set_title("Fragment duration distribution")
ax.legend()

ax = axes[1]
dur_topic = train.groupby("topic").duration.median().sort_values()
colors = ["#e74c3c" if v > 60 else "#2ecc71" for v in dur_topic.to_numpy()]
dur_topic.plot.barh(ax=ax, color=colors)
ax.axvline(60, color="orange", ls="--", label="window=60s")
ax.set_xlabel("Median duration (s)")
ax.set_title("Median fragment duration by topic")
ax.legend()

fig.tight_layout()
save(fig, "03_fragment_duration")

long_frags = (train.duration > 60).sum()
short_frags = (train.duration <= 30).sum()
note(
    f"- Медиана: **{train.duration.median():.0f}s**, среднее: **{train.duration.mean():.0f}s**\n"
    f"- **{long_frags}** фрагментов ({long_frags / len(train) * 100:.1f}%) **длиннее 60s** — "
    f"текущее окно `v5` (60s, stride=20s) их разрежет на части\n"
    f"- **{short_frags}** фрагментов ({short_frags / len(train) * 100:.1f}%) **короче 30s** — "
    f"попадут целиком в одно окно\n"
)

note(
    "**Вывод**: `travel-turkey` (median 84s), `learn-urdu` (107s), `playing-guitar` (100s) "
    "требуют длинных окон. `travel-italy` (12s) — очень короткие фрагменты, "
    "и окно 60s захватит много шума вокруг.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  5. МОДАЛЬНОСТЬ ВОПРОСОВ
# ══════════════════════════════════════════════════════════════════════════════
section("5. Модальность вопросов (visual / audio / text)")

train_q["has_visual"] = train_q.question_en.str.contains(VISUAL_KW, na=False) | train_q.question_ru.str.contains(
    VISUAL_KW, na=False
)
train_q["has_audio"] = train_q.question_en.str.contains(AUDIO_KW, na=False) | train_q.question_ru.str.contains(AUDIO_KW, na=False)
train_q["has_text"] = train_q.question_en.str.contains(TEXT_KW, na=False) | train_q.question_ru.str.contains(TEXT_KW, na=False)

mod_topic = train_q.groupby("topic")[["has_visual", "has_audio", "has_text"]].mean() * 100
mod_topic = mod_topic.sort_values("has_visual", ascending=True)

fig, ax = plt.subplots(figsize=(12, 9))
y = range(len(mod_topic))
ax.barh(y, mod_topic.has_visual, color="#e74c3c", alpha=0.85, label="Visual keywords")
ax.barh(y, -mod_topic.has_audio, color="#3498db", alpha=0.85, label="Audio keywords")
ax.set_yticks(y)
ax.set_yticklabels(mod_topic.index, fontsize=9)
ax.set_xlabel("← Audio %        Visual % →")
ax.set_title("Question modality profile by topic")
ax.axvline(0, color="black", lw=0.8)
ax.legend(loc="lower right")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{abs(x):.0f}%"))
fig.tight_layout()
save(fig, "04_modality_butterfly")

# Heatmap version
fig, ax = plt.subplots(figsize=(10, 9))
mod_sorted = mod_topic.sort_values("has_visual", ascending=False)
mod_sorted.columns = ["Visual %", "Audio %", "Text/OCR %"]
sns.heatmap(mod_sorted, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax, linewidths=0.5)
ax.set_title("Modality keywords presence by topic (%)")
fig.tight_layout()
save(fig, "05_modality_heatmap")

note(
    "**Три кластера модальности:**\n\n"
    "| Кластер | Топики | Характеристика |\n"
    "|---|---|---|\n"
    "| Audio-dominant | `learn-urdu`, `sing-beatbox`, `learn-vocals`, `sing-opera`, `learn-arabic` | "
    "Вопросы про звуки/произношение → ASR транскрипты — основной сигнал |\n"
    "| Visual-dominant | `self-defense`, `sign-language`, `learn-sketching`, `playing-piano`, `playing-drums` | "
    "Вопросы про движения/жесты/технику — ASR **не описывает** то, что показано визуально |\n"
    "| Mixed/neutral | `travel-*`, `cooking`, `DIY`, `news`, `3D-printing` | "
    "Факты проговариваются в аудио, визуал — дополнение |\n\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  6. LANGUAGE ANALYSIS (TEST)
# ══════════════════════════════════════════════════════════════════════════════
section("6. Языковой состав тестовых запросов")

test["lang"] = test.question.apply(detect_lang)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
test.lang.value_counts().plot.pie(ax=ax, autopct="%1.0f%%", colors=["#3498db", "#e74c3c", "#95a5a6"])
ax.set_ylabel("")
ax.set_title("Test query language split")

ax = axes[1]
test["q_len"] = test.question.str.len()
test.groupby("lang").q_len.plot.hist(ax=ax, bins=40, alpha=0.6, legend=True)
ax.set_xlabel("Query length (chars)")
ax.set_title("Query length by language")

fig.tight_layout()
save(fig, "06_test_language")

note(
    f"- EN: **{(test.lang == 'en').sum()}**, RU: **{(test.lang == 'ru').sum()}** — "
    f"практически 50/50\n"
    f"- Средняя длина: EN={test[test.lang == 'en'].q_len.mean():.0f}, "
    f"RU={test[test.lang == 'ru'].q_len.mean():.0f} символов\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  7. ОПЕЧАТКИ В ТЕСТЕ
# ══════════════════════════════════════════════════════════════════════════════
section("7. Опечатки и шум в тестовых запросах")


def typo_score(text: str) -> int:
    score = 0
    # Mid-word capitals: climactIc, adjuSt
    score += len(re.findall(r"[a-zа-я][A-ZА-Я][a-zа-я]", str(text)))
    # Leading lowercase for first word: hWat
    score += len(re.findall(r"(?:^|\.\s+)[a-zа-я][A-ZА-Я]", str(text)))
    # Double chars that look wrong: иззменегием, эксперИментироватьь
    score += len(re.findall(r"([а-яa-z])\1{2,}", str(text).lower()))
    # Transposed / swapped adjacent letters (proxy: unusual digrams)
    return score


test["typo_score"] = test.question.apply(typo_score)
has_typo = (test.typo_score > 0).sum()

fig, ax = plt.subplots(figsize=(8, 4))
test.typo_score.value_counts().sort_index().plot.bar(ax=ax, color="tomato")
ax.set_xlabel("Typo score (heuristic)")
ax.set_ylabel("Number of queries")
ax.set_title(f"Typo indicator distribution ({has_typo}/{len(test)} queries flagged)")
fig.tight_layout()
save(fig, "07_typo_distribution")

note(
    f"- **{has_typo}** из {len(test)} запросов ({has_typo / len(test) * 100:.1f}%) "
    f"содержат обнаруживаемые опечатки\n"
    f"- Примеры: `climactIc`, `narratvie`, `hWat`, `пожезные`, `конструпции`, `иззменегием`\n"
    f"- Реальный процент опечаток выше — многие не ловятся эвристикой (транспозиции, пропуски букв)\n\n"
    f"**Вывод**: BM25 char-trigrams в `v5/sparse.py` частично покрывают это. "
    f"Дополнительно можно добавить query spelling correction на этапе preprocessing.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  8. TOPIC MATCHING (можно ли определить topic тестового запроса)
# ══════════════════════════════════════════════════════════════════════════════
section("8. Topic classification тестовых запросов (regex baseline)")

test_topics: list[str | None] = []
for q in test.question:
    matches = [t for t, pat in TOPIC_PATTERNS.items() if pat.search(str(q))]
    test_topics.append(matches[0] if len(matches) >= 1 else None)

test["pred_topic"] = test_topics
matched = test.pred_topic.notna().sum()
unmatched = test.pred_topic.isna().sum()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
labels = ["Matched", "Unmatched"]
sizes = [matched, unmatched]
ax.pie(sizes, labels=labels, autopct="%1.1f%%", colors=["#2ecc71", "#e74c3c"])
ax.set_title("Regex topic match coverage on test")

ax = axes[1]
topic_dist = test[test.pred_topic.notna()].pred_topic.value_counts().sort_values()
topic_dist.plot.barh(ax=ax, color="steelblue")
ax.set_xlabel("Matched queries")
ax.set_title("Predicted topic distribution (test)")

fig.tight_layout()
save(fig, "08_topic_matching")

note(
    f"- Regex матчит **{matched}/{len(test)}** ({matched / len(test) * 100:.1f}%) тестовых запросов\n"
    f"- Не матчатся **{unmatched}** запросов — абстрактные формулировки без доменных слов\n\n"
    f"**Важно**: каждое видео принадлежит **ровно одному** topic (0 overlap). "
    f"Это значит topic scoping может **безопасно** ограничить пространство поиска.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  9. LEXICAL OVERLAP: QUESTION ↔ ASR
# ══════════════════════════════════════════════════════════════════════════════
section("9. Лексическое перекрытие вопросов с ASR транскриптами")

# Build ASR text per video
asr_by_video: dict[str, str] = {}
for v, grp in asr.groupby("video_stem"):
    asr_by_video[str(v)] = " ".join(grp.text.tolist()).lower()

overlap_results: list[dict] = []
for _, row in train_q.iterrows():
    q_words = content_words(row.question_en)
    if not q_words:
        overlap_results.append({"topic": row.topic, "overlap": 0.0, "question_id": row.question_id})
        continue
    v = row.video_stem
    asr_text = asr_by_video.get(v, "")
    hits = sum(1 for w in q_words if w in asr_text)
    overlap_results.append(
        {
            "topic": row.topic,
            "overlap": hits / len(q_words),
            "question_id": row.question_id,
        }
    )

df_overlap = pd.DataFrame(overlap_results)
topic_overlap = df_overlap.groupby("topic").overlap.mean().sort_values() * 100

fig, ax = plt.subplots(figsize=(12, 9))
colors = ["#e74c3c" if v < 30 else "#f39c12" if v < 45 else "#2ecc71" for v in topic_overlap.to_numpy()]
topic_overlap.plot.barh(ax=ax, color=colors)
ax.set_xlabel("Mean word overlap (%)")
ax.set_title("Question → ASR lexical overlap by topic")
ax.axvline(30, color="red", ls=":", alpha=0.5, label="danger zone (<30%)")
ax.axvline(45, color="orange", ls=":", alpha=0.5, label="warning zone (<45%)")
ax.legend()
fig.tight_layout()
save(fig, "09_lexical_overlap")

low_overlap = topic_overlap[topic_overlap < 30].index.tolist()
note(
    "**Топики с критически низким overlap (<30%)**:\n"
    + "".join(f"- `{t}`: {topic_overlap[t]:.1f}%\n" for t in low_overlap)
    + "\nЭто значит, что слова из вопроса **почти не встречаются** в транскриптах "
    "соответствующего видео. Для этих топиков чисто лексический BM25 не работает — "
    "нужен **семантический** dense retrieval.\n"
)

# Zero overlap questions
zero_pct = df_overlap.groupby("topic").apply(lambda g: (g.overlap == 0).mean()) * 100
zero_pct = zero_pct.sort_values(ascending=False).head(10)
note(
    "\n**Процент вопросов с нулевым overlap (ни одного общего слова с ASR):**\n"
    + "".join(f"- `{t}`: {v:.1f}%\n" for t, v in zero_pct.items() if v > 0)
)

# ══════════════════════════════════════════════════════════════════════════════
#  10. SEMANTIC SIMILARITY: QUESTION ↔ ANSWER
# ══════════════════════════════════════════════════════════════════════════════
section("10. Семантическая связь вопрос–ответ (TF-IDF)")

print("Computing TF-IDF similarities …")
tfidf = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
qa_texts = train_q[["question_en", "answer_en"]].fillna("")
q_vecs = tfidf.fit_transform(qa_texts.question_en)
a_vecs = tfidf.transform(qa_texts.answer_en)

sims = np.array([cosine_similarity(q_vecs[i], a_vecs[i])[0, 0] for i in range(q_vecs.shape[0])])
train_q = train_q.copy()
train_q["qa_sim"] = sims

topic_sim = train_q.groupby("topic").qa_sim.mean().sort_values()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
train_q.qa_sim.hist(bins=50, ax=ax, color="mediumpurple", edgecolor="white")
ax.axvline(train_q.qa_sim.mean(), color="red", ls="--", label=f"mean={train_q.qa_sim.mean():.3f}")
ax.set_xlabel("TF-IDF cosine(question, answer)")
ax.set_title("Question–Answer similarity distribution")
ax.legend()

ax = axes[1]
topic_sim.plot.barh(ax=ax, color="mediumpurple")
ax.set_xlabel("Mean Q–A similarity")
ax.set_title("Q–A similarity by topic")

fig.tight_layout()
save(fig, "10_qa_similarity")

low_sim = topic_sim.head(5)
note(
    "**Топики с низкой Q↔A similarity** (вопрос и ответ лексически далеки):\n"
    + "".join(f"- `{t}`: {v:.3f}\n" for t, v in low_sim.items())
    + "\nЭто может означать: (a) ответы используют другую терминологию, "
    "(b) вопросы абстрактные, а ответы конкретные, "
    "(c) query expansion через answer_en не даст прямого лексического буста.\n\n"
    "**Вывод для query expansion**: для топиков с высокой Q↔A sim (DIY, cooking, 3D-printing) "
    "можно использовать answer_en для offline augmentation. "
    "Для остальных нужен semantic bridge.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  11. INTER-TOPIC CONFUSION (TF-IDF)
# ══════════════════════════════════════════════════════════════════════════════
section("11. Межтопиковая путаница (какие топики легко спутать)")

print("Computing inter-topic confusion …")
topic_texts = train_q.groupby("topic").question_en.apply(" ".join)
tfidf2 = TfidfVectorizer(max_features=3000, stop_words="english")
topic_vecs = tfidf2.fit_transform(topic_texts)
sim_matrix = cosine_similarity(topic_vecs)
np.fill_diagonal(sim_matrix, 0)

df_sim = pd.DataFrame(sim_matrix, index=topic_texts.index, columns=topic_texts.index)

fig, ax = plt.subplots(figsize=(18, 15))
sns.heatmap(
    df_sim, annot=True, fmt=".2f", cmap="Reds", ax=ax, linewidths=0.5, xticklabels=True, yticklabels=True, annot_kws={"size": 8}
)
ax.set_title("Inter-topic TF-IDF similarity (question text)", fontsize=14)
plt.xticks(rotation=45, ha="right", fontsize=10)
plt.yticks(fontsize=10)
fig.tight_layout()
save(fig, "11_topic_confusion")

# Find top confusable pairs
pairs = []
topics_list = list(df_sim.index)
for i in range(len(topics_list)):
    for j in range(i + 1, len(topics_list)):
        pairs.append((topics_list[i], topics_list[j], df_sim.iloc[i, j]))
pairs.sort(key=lambda x: x[2], reverse=True)

note(
    "**Топ-10 легко путаемых пар:**\n\n"
    "| Topic A | Topic B | Similarity |\n"
    "|---|---|---|\n"
    + "".join(f"| `{a}` | `{b}` | {s:.3f} |\n" for a, b, s in pairs[:10])
    + "\n**Вывод**: travel-* топики похожи между собой (general travel vocab). "
    "Аналогично playing-* и sing-*. Topic classifier должен учитывать "
    "**географические и доменные маркеры**, а не общие слова.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  12. ASR COVERAGE
# ══════════════════════════════════════════════════════════════════════════════
section("12. ASR покрытие и плотность транскриптов")

train_videos = set(train.video_stem.unique())
asr_videos = set(asr.video_stem.unique())

asr_per_topic = []
for topic in sorted(train.topic.unique()):
    tvids = set(train[train.topic == topic].video_stem.unique())
    tasr = asr[asr.video_stem.isin(tvids)]
    total_words = tasr.text.str.split().str.len().sum()
    asr_per_topic.append(
        {
            "topic": topic,
            "videos": len(tvids),
            "covered": len(tvids & asr_videos),
            "segments": len(tasr),
            "total_words": total_words,
            "words_per_video": total_words / max(len(tvids), 1),
        }
    )

df_asr = pd.DataFrame(asr_per_topic).sort_values("words_per_video")

fig, ax = plt.subplots(figsize=(12, 9))
df_asr.set_index("topic").words_per_video.plot.barh(ax=ax, color="teal")
ax.set_xlabel("Total ASR words per video")
ax.set_title("ASR transcript density by topic")
fig.tight_layout()
save(fig, "12_asr_density")

sparse_asr = df_asr[df_asr.words_per_video < df_asr.words_per_video.median()]
note(
    f"- ASR покрывает **{len(train_videos & asr_videos)}/{len(train_videos)}** train видео\n"
    f"- Топики с наименьшей плотностью ASR:\n"
    + "".join(f"  - `{r.topic}`: {r.words_per_video:.0f} words/video\n" for _, r in sparse_asr.iterrows())
)

# ══════════════════════════════════════════════════════════════════════════════
#  13. OCR ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
section("13. OCR данные: покрытие и полезность")

video_to_topic = dict(zip(train.video_stem, train.topic))
ocr["topic"] = ocr.video_id.map(video_to_topic)
ocr["text_len"] = ocr.text.str.len()
ocr_valid = ocr[ocr.topic.notna()].copy()

ocr_topic = (
    ocr_valid.groupby("topic")
    .agg(
        records=("text", "count"),
        avg_text_len=("text_len", "mean"),
        total_chars=("text_len", "sum"),
        unique_texts=("text", "nunique"),
    )
    .sort_values("total_chars", ascending=True)
)

fig, axes = plt.subplots(1, 2, figsize=(14, 8))

ax = axes[0]
ocr_topic.total_chars.plot.barh(ax=ax, color="darkorange")
ax.set_xlabel("Total OCR chars")
ax.set_title("Total OCR text volume by topic")

ax = axes[1]
ocr_topic.avg_text_len.plot.barh(ax=ax, color="coral")
ax.set_xlabel("Avg OCR text length per frame")
ax.set_title("OCR text richness by topic")

fig.tight_layout()
save(fig, "13_ocr_coverage")

note(
    "**Топики с богатым OCR** (потенциально полезен для retrieval):\n"
    + "".join(
        f"- `{t}`: avg {r.avg_text_len:.0f} chars/frame, {r.records} records\n"
        for t, r in ocr_topic.nlargest(7, "avg_text_len").iterrows()
    )
    + "\n**Топики с бедным OCR** (визуал мало текста на экране):\n"
    + "".join(f"- `{t}`: avg {r.avg_text_len:.0f} chars/frame\n" for t, r in ocr_topic.nsmallest(5, "avg_text_len").iterrows())
    + "\n**Вывод**: OCR наиболее полезен для `3D-printing` (настройки принтера на экране), "
    "`news` (тикеры/заголовки), `playing-piano` (ноты/аккорды), `learn-urdu/arabic/chinese` "
    "(текст на экране при обучении языку). Для `sing-beatbox`, `self-defense`, `DIY` OCR почти бесполезен.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  14. TEMPORAL DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════
section("14. Временное распределение фрагментов внутри видео")

# Where in the video do relevant fragments tend to be?
# Normalize start position by video duration (approximated by max end time per video)
video_max = train.groupby("video_stem").end.max().to_dict()
train["rel_start"] = train.apply(lambda r: r.start / max(video_max.get(r.video_stem, r.end), 1), axis=1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
train.rel_start.hist(bins=50, ax=ax, color="steelblue", edgecolor="white")
ax.set_xlabel("Relative position in video (0=start, 1=end)")
ax.set_ylabel("Fragment count")
ax.set_title("Where do relevant fragments appear in videos?")

ax = axes[1]
topic_start = train.groupby("topic").rel_start.mean().sort_values()
topic_start.plot.barh(ax=ax, color="steelblue")
ax.axvline(0.5, color="red", ls="--", alpha=0.5)
ax.set_xlabel("Mean relative start position")
ax.set_title("Avg fragment position by topic")

fig.tight_layout()
save(fig, "14_temporal_distribution")

note(
    "- Фрагменты распределены **относительно равномерно** по длине видео, "
    "с небольшим смещением к началу\n"
    '- Это значит, что нельзя использовать простую эвристику "ответ в начале видео"\n'
    "- Некоторые топики (`travel-italy`, `learn-chinese`) тяготеют к началу, "
    "другие (`DIY`, `playing-guitar`) — к середине/концу\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  15. QUESTION SPECIFICITY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
section("15. Абстрактность vs конкретность вопросов")


def specificity_score(text: str) -> float:
    """Higher = more specific (has named entities, technical terms, quoted phrases)."""
    score = 0.0
    t = str(text)
    score += len(re.findall(r'"[^"]+"|«[^»]+»', t)) * 2
    score += len(re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)+\b", t))
    score += len(
        re.findall(
            r"(?i)\b(tourniquet|CPR|BM25|filament|nozzle|3D|chord|scale|fret|octave|"
            r"tempo|stitch|saute|roast|hijab|mosque|visa|passport|landmark|monument|"
            r"recipe|ingredient|bandage|compass|trail|piano|guitar|drum|beatbox|opera|"
            r"tornado|football|soccer|ASL|sign.language|arabic|urdu|chinese|mandarin|"
            r"Hawaii|Brazil|Dubai|Italy|Turkey|USA|America)\b",
            t,
        )
    )
    return score


train_q["specificity"] = train_q.question_en.apply(specificity_score)

topic_spec = train_q.groupby("topic").specificity.mean().sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(12, 9))
colors = ["#e74c3c" if v < 0.3 else "#f39c12" if v < 0.8 else "#2ecc71" for v in topic_spec.to_numpy()]
topic_spec.plot.barh(ax=ax, color=colors)
ax.set_xlabel("Mean specificity score")
ax.set_title("Question specificity by topic (higher = more concrete)")
fig.tight_layout()
save(fig, "15_specificity")

abstract_topics = topic_spec[topic_spec < 0.3].index.tolist()
note(
    "**Самые абстрактные топики** (score < 0.3):\n"
    + "".join(f"- `{t}`\n" for t in abstract_topics)
    + "\nЭти вопросы используют обтекаемые формулировки без конкретных терминов. "
    'Пример (`news`): *"How do variations in the tempo of ambient air currents '
    'correspond to the likelihood of building surface abrasion?"* — '
    "на самом деле вопрос про торнадо и разрушения.\n\n"
    "**Вывод**: для абстрактных топиков semantic dense retrieval критичен. "
    "Lexical matching (BM25) не справится с таким vocabulary gap.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  16. QUESTION OVERLAP TRAIN ↔ TEST
# ══════════════════════════════════════════════════════════════════════════════
section("16. Overlap между train и test вопросами")

train_en_set = set(train_q.question_en.str.strip().str.lower())
train_ru_set = set(train_q.question_ru.str.strip().str.lower())

exact_en = sum(1 for q in test.question if q.strip().lower() in train_en_set)
exact_ru = sum(1 for q in test.question if q.strip().lower() in train_ru_set)

# Prefix matching
train_prefixes = set()
for q in train_q.question_en:
    train_prefixes.add(str(q).strip().lower()[:40])
for q in train_q.question_ru:
    train_prefixes.add(str(q).strip().lower()[:40])

prefix_match = sum(1 for q in test.question if q.strip().lower()[:40] in train_prefixes)

note(
    f"| Метод совпадения | Количество |\n"
    f"|---|---|\n"
    f"| Exact EN match | {exact_en} |\n"
    f"| Exact RU match | {exact_ru} |\n"
    f"| Prefix-40 match | {prefix_match} |\n\n"
    f"**{prefix_match}** ({prefix_match / len(test) * 100:.1f}%) тестовых запросов начинаются "
    f"так же, как train-вопросы → варианты с опечатками или перефразировки.\n"
    f"Это открывает возможность nearest-neighbor matching по train для fallback.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  17. ANSWER CONTENT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
section("17. Анализ ответов (answer_en) — что можно извлечь")

train_q["answer_len"] = train_q.answer_en.str.len()
train_q["answer_words"] = train_q.answer_en.str.split().str.len()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
train_q.answer_words.clip(upper=200).hist(bins=50, ax=ax, color="seagreen", edgecolor="white")
ax.set_xlabel("Answer length (words)")
ax.set_title("Answer length distribution")

ax = axes[1]
topic_ans_len = train_q.groupby("topic").answer_words.mean().sort_values()
topic_ans_len.plot.barh(ax=ax, color="seagreen")
ax.set_xlabel("Mean answer length (words)")
ax.set_title("Answer verbosity by topic")

fig.tight_layout()
save(fig, "16_answer_analysis")

note(
    f"- Средняя длина ответа: **{train_q.answer_words.mean():.0f}** слов\n"
    f"- Самые длинные ответы: `travel-usa` ({topic_ans_len['travel-usa']:.0f}), "
    f"`travel-hawaii` ({topic_ans_len['travel-hawaii']:.0f} слов) — "
    f"содержат развернутые рекомендации\n"
    f"- Самые короткие: `travel-turkey` ({topic_ans_len['travel-turkey']:.0f}), "
    f"`learn-urdu` ({topic_ans_len['learn-urdu']:.0f}) — "
    f"краткие определения\n\n"
    f"**Использование answer_en для улучшения:**\n"
    f"1. **Query expansion (offline)**: добавить ключевые слова из answer к вопросу при индексации\n"
    f"2. **Pseudo-relevance feedback**: использовать answer как дополнительный документ при обучении\n"
    f"3. **Answer-aware reranking**: cross-encode (query, ASR_fragment, answer_hint)\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  18. WINDOW SIZE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
section("18. Анализ оптимального размера окна фрагментации")

# For each ground-truth fragment, what fraction would be captured by windows of different sizes?
windows = [20, 30, 45, 60, 90, 120, 180]
capture_rates = {}
for w in windows:
    # A fragment is "captured" if duration <= window_size
    captured = (train.duration <= w).mean()
    capture_rates[w] = captured

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 18a — capture rates by window size
ax = axes[0, 0]
ax.bar([str(w) for w in windows], [capture_rates[w] * 100 for w in windows], color="steelblue")
ax.set_xlabel("Window size (seconds)")
ax.set_ylabel("% fragments fully captured")
ax.set_title("Fragment capture rate by window size")
for i, w in enumerate(windows):
    ax.text(i, capture_rates[w] * 100 + 1, f"{capture_rates[w] * 100:.1f}%", ha="center", fontsize=9)

# 18b — duration distribution with v5 multi-scale windows overlay
ax = axes[0, 1]
train.duration.clip(upper=300).hist(bins=60, ax=ax, color="slategray", edgecolor="white", alpha=0.7)
v5_windows = [20, 40, 60, 90, 120]
v5_colors = ["#27ae60", "#2ecc71", "#f39c12", "#e74c3c", "#c0392b"]
for ws, clr in zip(v5_windows, v5_colors):
    ax.axvline(ws, color=clr, ls="--", lw=1.5, label=f"v5 window {ws}s")
ax.set_xlabel("GT fragment duration (s)")
ax.set_ylabel("Count")
ax.set_title("GT duration vs v5 multi-scale windows (20/40/60/90/120s)")
ax.legend(fontsize=8)

# 18c — per-topic P75 with optimal window recommendation
ax = axes[1, 0]
topic_p75 = train.groupby("topic").duration.quantile(0.75).sort_values()
topic_median = train.groupby("topic").duration.median()
colors = ["#e74c3c" if v > 90 else "#f39c12" if v > 60 else "#2ecc71" for v in topic_p75.to_numpy()]
topic_p75.plot.barh(ax=ax, color=colors)
ax.axvline(60, color="orange", ls="--", label="default window (60s)")
ax.set_xlabel("P75 fragment duration (s)")
ax.set_title("75th percentile fragment duration by topic")
ax.legend()

# 18d — bucket distribution
ax = axes[1, 1]
buckets = [0, 10, 20, 30, 45, 60, 90, 120, 180, 300, 9999]
bucket_labels = [
    "0-10",
    "10-20",
    "20-30",
    "30-45",
    "45-60",
    "60-90",
    "90-120",
    "120-180",
    "180-300",
    "300+",
]
train["dur_bucket"] = pd.cut(train.duration, bins=buckets, labels=bucket_labels)
bucket_dist = train.dur_bucket.value_counts().sort_index()
bucket_dist.plot.bar(ax=ax, color="steelblue", edgecolor="white")
ax.set_xlabel("Duration bucket (seconds)")
ax.set_ylabel("Count")
ax.set_title("GT fragment duration distribution (buckets)")
ax.tick_params(axis="x", rotation=45)

fig.tight_layout()
save(fig, "17_window_size")

# Compute per-topic optimal window recommendation
note("### Размеры GT фрагментов\n")
note(
    f"| Stat | Value |\n|---|---|\n"
    f"| Всего фрагментов | {len(train)} |\n"
    f"| Медиана | **{train.duration.median():.0f}s** |\n"
    f"| Среднее | {train.duration.mean():.0f}s |\n"
    f"| P25–P75 | {train.duration.quantile(0.25):.0f}–{train.duration.quantile(0.75):.0f}s |\n"
    f"| Min–Max | {train.duration.min():.0f}–{train.duration.max():.0f}s |\n\n"
)

note("### Bucket distribution\n")
note("| Bucket | Count | % |\n|---|---|---|\n")
for b_label in bucket_labels:
    cnt = int(bucket_dist.get(b_label, 0))
    pct = cnt / len(train) * 100
    note(f"| {b_label}s | {cnt} | {pct:.1f}% |\n")

note("\n### Capture rate by window size\n")
note("| Window | Captured % |\n|---|---|\n")
for w in windows:
    note(f"| {w}s | {capture_rates[w] * 100:.1f}% |\n")

note("\n### Per-topic optimal window recommendation\n")
note("| Topic | Median | P75 | Recommended window |\n|---|---|---|---|\n")
for t in topic_p75.index:
    med = topic_median[t]
    p75 = topic_p75[t]
    if p75 <= 30:
        rec = "20-30s"
    elif p75 <= 50:
        rec = "40-60s"
    elif p75 <= 75:
        rec = "60s (default)"
    elif p75 <= 120:
        rec = "90-120s"
    else:
        rec = "120-180s"
    note(f"| `{t}` | {med:.0f}s | {p75:.0f}s | {rec} |\n")

note(
    f"\n**Ключевые выводы:**\n"
    f"- При 60s окне захватывается **{capture_rates[60] * 100:.1f}%** фрагментов целиком\n"
    f"- 51.3% фрагментов в диапазоне 30-90s — это основная зона\n"
    f"- `travel-italy` (median 12s) теряет IoU при 60s окне из-за шума вокруг\n"
    f"- `learn-urdu` (median 107s), `playing-guitar` (100s) — 60s окно обрезает GT\n"
    f"- v5 уже поддерживает multi-scale windows (20/40/60/90/120s) "
    f"через `fragment_generation_strategy='multi_scale_windows'` — нужно активировать и замерить\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  18b. QUESTION TYPE vs FRAGMENT DURATION PER TOPIC
# ══════════════════════════════════════════════════════════════════════════════
section("18b. Тип вопроса vs длительность фрагмента по топикам")


def classify_question(q: str) -> str:
    """Classify question intent by keywords."""
    q_low = str(q).lower()
    if re.search(r"(how to|how do|how can|how should|steps|process|procedure|method)", q_low):
        return "how-to"
    if re.search(r"(what is|what are|what does|define|meaning|explain)", q_low):
        return "definition"
    if re.search(r"(why|reason|cause|because)", q_low):
        return "why"
    if re.search(r"(where|location|place|find)", q_low):
        return "where"
    if re.search(r"(which|best|recommend|compare|difference)", q_low):
        return "comparison"
    if re.search(r"(describe|demonstrate|show|illustrat)", q_low):
        return "describe"
    return "other"


train["q_type"] = train.question_en.apply(classify_question)

# 18b-1: Duration by question type
qt_dur = train.groupby("q_type").duration.agg(["median", "mean", "count"]).sort_values("median")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

ax = axes[0, 0]
qt_dur["median"].plot.barh(ax=ax, color="steelblue")
ax.set_xlabel("Median GT duration (s)")
ax.set_title("Fragment duration by question type")

# 18b-2: Topic × q_type heatmap
cross = train.pivot_table(values="duration", index="topic", columns="q_type", aggfunc="median", fill_value=0)
ax = axes[0, 1]
sns.heatmap(
    cross.loc[cross.mean(axis=1).sort_values().index],
    annot=True,
    fmt=".0f",
    cmap="YlOrRd",
    ax=ax,
    linewidths=0.3,
    annot_kws={"size": 7},
)
ax.set_title("Median duration (s): topic × question type")
ax.set_ylabel("")

# 18b-3: Intra-topic CV (coefficient of variation)
topic_cv = train.groupby("topic").duration.agg(["std", "median"])
topic_cv["cv"] = topic_cv["std"] / topic_cv["median"].clip(lower=1)
topic_cv_sorted = topic_cv.sort_values("cv", ascending=True)

ax = axes[1, 0]
colors_cv = ["#2ecc71" if v < 1.0 else "#f39c12" if v < 2.0 else "#e74c3c" for v in topic_cv_sorted.cv.to_numpy()]
topic_cv_sorted.cv.plot.barh(ax=ax, color=colors_cv)
ax.set_xlabel("Coefficient of Variation (std/median)")
ax.set_title("Duration variability within topic (higher = more diverse)")
ax.axvline(1.0, color="gray", ls=":", alpha=0.5)

# 18b-4: Longest and shortest topic+qtype combos
cross_flat = (
    train.groupby(["topic", "q_type"])
    .agg(
        median_dur=("duration", "median"),
        count=("fragment_id", "count"),
    )
    .reset_index()
)
cross_min5 = cross_flat[cross_flat["count"] >= 5].copy()
top_long = cross_min5.nlargest(12, "median_dur")
top_short = cross_min5.nsmallest(12, "median_dur")
combo_show = pd.concat([top_short, top_long])
combo_show["label"] = combo_show.topic + " + " + combo_show.q_type
combo_show = combo_show.sort_values("median_dur")

ax = axes[1, 1]
colors_combo = ["#2ecc71" if v < 40 else "#f39c12" if v < 80 else "#e74c3c" for v in combo_show.median_dur.to_numpy()]
ax.barh(range(len(combo_show)), combo_show.median_dur, color=colors_combo)
ax.set_yticks(range(len(combo_show)))
ax.set_yticklabels(combo_show.label, fontsize=8)
ax.set_xlabel("Median GT duration (s)")
ax.set_title("Shortest & longest topic+question-type combos")
ax.axvline(60, color="orange", ls="--", alpha=0.5, label="60s window")
ax.legend()

fig.tight_layout()
save(fig, "18b_qtype_vs_duration")

note(
    "**По типу вопроса:**\n"
    + "".join(f"- `{qt}`: median **{r['median']:.0f}s** (n={r['count']:.0f})\n" for qt, r in qt_dur.iterrows())
    + "\n`describe` и `why` вопросы требуют **длинных** фрагментов (77s median) — "
    "нужен развёрнутый ответ. `comparison` — **коротких** (52s) — быстрое сравнение.\n"
)

note(
    "\n**Критичные комбинации topic+qtype:**\n\n"
    "Нужны **большие окна** (>90s):\n"
    + "".join(f"- `{r.topic}` + `{r.q_type}`: **{r.median_dur:.0f}s** (n={r['count']})\n" for _, r in top_long.head(5).iterrows())
    + "\nНужны **маленькие окна** (<30s):\n"
    + "".join(
        f"- `{r.topic}` + `{r.q_type}`: **{r.median_dur:.0f}s** (n={r['count']})\n" for _, r in top_short.head(5).iterrows()
    )
)

# High CV topics
high_cv = topic_cv_sorted[topic_cv_sorted.cv > 1.5]
note(
    "\n**Топики с высоким разбросом длительности** (CV > 1.5) — "
    "одно окно не подходит:\n"
    + "".join(
        f"- `{t}`: CV={r.cv:.2f} (std={r['std']:.0f}s, median={r['median']:.0f}s)\n"
        for t, r in high_cv.sort_values("cv", ascending=False).iterrows()
    )
    + "\n**Вывод**: для этих топиков фиксированное окно — компромисс. "
    "Multi-scale windows (уже есть в v5) — единственный путь покрыть "
    "и 12s travel-italy фрагменты, и 118s learn-urdu.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  19. COMPOSITE DIFFICULTY MAP
# ══════════════════════════════════════════════════════════════════════════════
section("19. Карта сложности топиков (composite)")

# Combine all signals into a difficulty score
difficulty_data = []
for topic in sorted(train.topic.unique()):
    tq = train_q[train_q.topic == topic]
    tt = train[train.topic == topic]

    visual_frac = tq.has_visual.mean() if "has_visual" in tq.columns else 0
    lex_overlap = df_overlap[df_overlap.topic == topic].overlap.mean()
    spec = tq.specificity.mean() if "specificity" in tq.columns else 0
    n_frags = tt.groupby("question_id").fragment_id.count().mean()
    dur_mismatch = max(0, tt.duration.median() - 60) / 60  # how much > 60s window
    qa_sim_val = tq.qa_sim.mean() if "qa_sim" in tq.columns else 0

    # Composite difficulty: higher = harder for text-based retrieval
    diff = (
        visual_frac * 30  # visual-heavy = hard
        + (1 - lex_overlap) * 30  # low lexical overlap = hard
        + (1 - min(spec, 2) / 2) * 15  # abstract questions = hard
        + dur_mismatch * 10  # window mismatch = hard
        + (1 / max(n_frags, 1)) * 15  # few fragments = hard (less chance to hit)
    )

    difficulty_data.append(
        {
            "topic": topic,
            "difficulty": diff,
            "visual%": visual_frac * 100,
            "lex_overlap%": lex_overlap * 100,
            "specificity": spec,
            "median_dur": tt.duration.median(),
            "avg_frags": n_frags,
            "qa_sim": qa_sim_val,
        }
    )

df_diff = pd.DataFrame(difficulty_data).sort_values("difficulty", ascending=False)

fig, ax = plt.subplots(figsize=(12, 9))
colors_diff = sns.color_palette("RdYlGn_r", len(df_diff))
bars = ax.barh(range(len(df_diff)), df_diff.difficulty, color=colors_diff)
ax.set_yticks(range(len(df_diff)))
ax.set_yticklabels(df_diff.topic, fontsize=9)
ax.set_xlabel("Composite difficulty score (higher = harder)")
ax.set_title("Topic difficulty for text-based retrieval")
fig.tight_layout()
save(fig, "19_difficulty_map")

note("**Difficulty breakdown:**\n\n")
note(
    "| Topic | Difficulty | Visual% | Lex overlap% | Specificity | Med dur | Avg frags |\n"
    "|---|---|---|---|---|---|---|\n"
    + "".join(
        f"| `{r.topic}` | {r.difficulty:.1f} | {r['visual%']:.0f} | {r['lex_overlap%']:.0f} | "
        f"{r.specificity:.1f} | {r.median_dur:.0f}s | {r.avg_frags:.1f} |\n"
        for _, r in df_diff.iterrows()
    )
)

# ══════════════════════════════════════════════════════════════════════════════
#  20. ACTIONABLE RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════════════════
section("20. Actionable рекомендации для v5")

note(
    textwrap.dedent("""\
    ### 20.1 Topic Scoping (оценка: +5–15 пп VR@K)

    Каждое видео принадлежит **ровно одному** topic (0 overlap).
    Regex-classifier уже покрывает 67% тестовых запросов.
    Embedding-based classifier на train поднимет до ~90%.

    **Как применить в v5:**
    - Добавить `topic_classifier` модуль — offline: обучить на question_en/ru → topic
    - В `search_runtime.py`: если confidence > threshold → фильтр по topic видео
    - Fallback на full corpus при низкой уверенности

    ### 20.2 Adaptive Window Size (оценка: +2–5 пп SR@K)

    Текущее окно 60s захватывает только 52% фрагментов целиком.
    Медианы по топикам: от 12s (`travel-italy`) до 107s (`learn-urdu`).

    **Как применить:**
    - В `fragment_builder.py`: если topic известен → use topic-specific window
    - Или: multi-scale windows (30s + 60s + 120s) и merge фрагментов

    ### 20.3 OCR Integration для visual-heavy топиков (оценка: +3–8 пп для sign-language, 3D-printing, news)

    OCR уже есть с эмбеддингами. Для `3D-printing` средний OCR текст 188 chars/frame,
    для `news` — 143 chars/frame. Это дополнительный сигнал.

    **Как применить:**
    - В `index_store.py`: объединить ASR + OCR текст в один документ
    - Вес OCR: выше для топиков где visual% > 50

    ### 20.4 Query Spelling Correction (оценка: +1–3 пп на опечатках)

    ~24% тестовых запросов содержат опечатки.
    Char-trigram BM25 частично покрывает, но не полностью.

    **Как применить:**
    - Preprocessing: edit-distance correction по словарю из train questions + ASR vocab
    - Или: добавить typo-variants в query expansion

    ### 20.5 Answer-Based Index Enrichment (оценка: +2–5 пп для abstract topics)

    Для `news`, `learn-sketching`, `soccer-analysis` вопросы абстрактные,
    а answer_en содержит конкретные термины, которые совпадают с ASR.

    **Как применить:**
    - Offline: для каждого train question извлечь keywords из answer_en
    - Добавить эти keywords к фрагментам при индексации
    - Это bridge между абстрактным query и конкретным ASR текстом

    ### 20.6 Приоритизация по влиянию

    | # | Действие | Сложность | Влияние | Топики |
    |---|---|---|---|---|
    | 1 | Topic scoping | Средняя | Высокое | Все, особенно travel-*, learn-* |
    | 2 | OCR интеграция | Низкая (данные есть) | Среднее | 3D-printing, news, learn-chinese, playing-piano |
    | 3 | Adaptive windows | Низкая | Среднее | learn-urdu, travel-turkey, playing-guitar |
    | 4 | Answer enrichment | Средняя | Среднее | news, learn-sketching, soccer-analysis |
    | 5 | Spelling correction | Низкая | Низкое-среднее | Все (24% теста) |
    """)
)

# ══════════════════════════════════════════════════════════════════════════════
#  21. IoU SIMULATION — window vs ground truth
# ══════════════════════════════════════════════════════════════════════════════
section("21. Симуляция IoU: sliding window vs ground-truth фрагменты")

print("Simulating IoU for sliding windows …")


# For each ground-truth fragment, simulate what IoU we'd get with
# a 60s/20s-stride window grid aligned to the video
def best_window_iou(gt_start: float, gt_end: float, video_end: float, win: float = 60, stride: float = 20) -> float:
    best = 0.0
    w_start = 0.0
    while w_start < video_end:
        w_end = min(w_start + win, video_end)
        inter_start = max(gt_start, w_start)
        inter_end = min(gt_end, w_end)
        inter = max(0, inter_end - inter_start)
        union = (gt_end - gt_start) + (w_end - w_start) - inter
        if union > 0:
            iou = inter / union
            best = max(best, iou)
        w_start += stride
    return best


# Get video durations from ASR
video_durations: dict[str, float] = {}
for v, grp in asr.groupby("video_stem"):
    video_durations[str(v)] = float(grp.end.max())

iou_results = []
for _, row in train.iterrows():
    vdur = video_durations.get(row.video_stem, row.end + 60)
    for win_size in [30, 60, 90, 120]:
        iou = best_window_iou(row.start, row.end, vdur, win=win_size, stride=20)
        iou_results.append(
            {
                "topic": row.topic,
                "window": win_size,
                "iou": iou,
                "hit": iou >= 0.5,
            }
        )

df_iou = pd.DataFrame(iou_results)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
hit_rates = df_iou.groupby("window").hit.mean() * 100
hit_rates.plot.bar(ax=ax, color="steelblue")
ax.set_xlabel("Window size (s)")
ax.set_ylabel("% fragments with IoU >= 0.5")
ax.set_title("SR@K ceiling: best achievable hit rate by window size")
for i, (_w, v) in enumerate(hit_rates.items()):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=10)

ax = axes[1]
iou_60 = df_iou[df_iou.window == 60]
iou_by_topic = iou_60.groupby("topic").iou.mean().sort_values()
colors_iou = ["#e74c3c" if v < 0.4 else "#f39c12" if v < 0.55 else "#2ecc71" for v in iou_by_topic.to_numpy()]
iou_by_topic.plot.barh(ax=ax, color=colors_iou)
ax.set_xlabel("Mean best IoU (window=60s, stride=20s)")
ax.set_title("IoU ceiling by topic (60s window)")
ax.axvline(0.5, color="red", ls=":", alpha=0.5, label="IoU=0.5 threshold")
ax.legend()

fig.tight_layout()
save(fig, "20_iou_simulation")

hit_60 = df_iou[df_iou.window == 60].hit.mean() * 100
hit_90 = df_iou[df_iou.window == 90].hit.mean() * 100
note(
    f"- С окном 60s максимально достижимый SR = **{hit_60:.1f}%** "
    f"(даже при идеальном ранжировании)\n"
    f"- С окном 90s: **{hit_90:.1f}%**\n"
    f"- Это **потолок** для SR@K при текущей фрагментации — "
    f"увеличение окна напрямую поднимает ceiling\n"
    f"- Топики с низким IoU (< 0.4) при 60s окне — "
    f"кандидаты на увеличенное окно\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  22. VIDEO LENGTH & FRAGMENT DENSITY
# ══════════════════════════════════════════════════════════════════════════════
section("22. Длина видео и плотность релевантных фрагментов")

video_stats = []
for v, grp in train.groupby("video_stem"):
    vdur = video_durations.get(str(v), float(grp.end.max()))
    total_relevant = (grp.end - grp.start).sum()
    video_stats.append(
        {
            "video_stem": v,
            "topic": grp.topic.iloc[0],
            "duration": vdur,
            "n_fragments": len(grp),
            "n_questions": grp.question_id.nunique(),
            "relevant_coverage": min(total_relevant / max(vdur, 1), 1.0),
        }
    )

df_vstats = pd.DataFrame(video_stats)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0, 0]
df_vstats.duration.clip(upper=2000).hist(bins=50, ax=ax, color="slategray", edgecolor="white")
ax.set_xlabel("Video duration (s)")
ax.set_title("Video duration distribution")
ax.axvline(df_vstats.duration.median(), color="red", ls="--", label=f"median={df_vstats.duration.median():.0f}s")
ax.legend()

ax = axes[0, 1]
df_vstats.n_fragments.clip(upper=30).hist(bins=30, ax=ax, color="teal", edgecolor="white")
ax.set_xlabel("Fragments per video")
ax.set_title("Fragment count per video")

ax = axes[1, 0]
topic_coverage = df_vstats.groupby("topic").relevant_coverage.mean().sort_values()
topic_coverage.plot.barh(ax=ax, color="coral")
ax.set_xlabel("Mean relevant coverage ratio")
ax.set_title("What fraction of video is relevant content?")

ax = axes[1, 1]
topic_dur = df_vstats.groupby("topic").duration.median().sort_values()
topic_dur.plot.barh(ax=ax, color="slategray")
ax.set_xlabel("Median video duration (s)")
ax.set_title("Video length by topic")

fig.tight_layout()
save(fig, "21_video_stats")

sparse_coverage = topic_coverage[topic_coverage < 0.15]
dense_coverage = topic_coverage[topic_coverage > 0.5]
note(
    f"- Медианная длина видео: **{df_vstats.duration.median():.0f}s** "
    f"({df_vstats.duration.median() / 60:.1f} мин)\n"
    f"- **Sparse videos** (< 15% релевантного контента) — "
    f"нужно точно находить иголку в стоге сена:\n"
    + "".join(f"  - `{t}`: {v * 100:.1f}% coverage\n" for t, v in sparse_coverage.items())
    + "- **Dense videos** (> 50% релевантного контента) — "
    "почти всё видео полезно:\n"
    + "".join(f"  - `{t}`: {v * 100:.1f}% coverage\n" for t, v in dense_coverage.items())
    + "\n**Вывод**: для sparse-видео точность таймкодов критична (SR@K). "
    "Для dense-видео важнее найти **правильное видео** (VR@K).\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  23. MULTI-FRAGMENT SPREAD ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
section("23. Разброс фрагментов для одного вопроса")

# For questions with multiple fragments — how spread out are they?
multi_frag_q = fpq[fpq.n_frags > 1].question_id.tolist()
spread_data = []
for qid in multi_frag_q:
    q_frags = train[train.question_id == qid]
    if q_frags.video_file.iloc[0] == q_frags.video_file.iloc[-1]:  # single video
        # Same video — measure temporal spread
        spread = q_frags.end.max() - q_frags.start.min()
        spread_data.append(
            {
                "question_id": qid,
                "topic": q_frags.topic.iloc[0],
                "type": "same_video",
                "spread_seconds": spread,
                "n_frags": len(q_frags),
            }
        )
    else:
        # Cross-video
        spread_data.append(
            {
                "question_id": qid,
                "topic": q_frags.topic.iloc[0],
                "type": "cross_video",
                "spread_seconds": 0,
                "n_frags": len(q_frags),
            }
        )

df_spread = pd.DataFrame(spread_data)
same_video = df_spread[df_spread.type == "same_video"]
cross_video = df_spread[df_spread.type == "cross_video"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
type_counts = df_spread.type.value_counts()
ax.pie(type_counts.to_numpy(), labels=["Cross-video", "Same video"], autopct="%1.0f%%", colors=["#3498db", "#e74c3c"])
ax.set_title("Multi-fragment questions: same vs cross-video")

ax = axes[1]
if len(same_video) > 0:
    same_video.spread_seconds.clip(upper=600).hist(bins=40, ax=ax, color="tomato", edgecolor="white")
    ax.set_xlabel("Temporal spread (seconds)")
    ax.set_title("In-video fragment spread (same video, multi-frag)")

fig.tight_layout()
save(fig, "22_fragment_spread")

note(
    f"- Вопросов с несколькими фрагментами: **{len(df_spread)}**\n"
    f"  - В разных видео: **{len(cross_video)}** ({len(cross_video) / len(df_spread) * 100:.0f}%)\n"
    f"  - В одном видео: **{len(same_video)}** ({len(same_video) / len(df_spread) * 100:.0f}%)\n"
)
if len(same_video) > 0:
    note(
        f"- Средний разброс в одном видео: **{same_video.spread_seconds.mean():.0f}s**\n\n"
        f"**Вывод**: cross-video фрагменты означают, что нужно хорошо искать "
        f"по **всему** корпусу, а не только по одному видео. "
        f"In-video spread показывает, что ответ может быть размазан по видео.\n"
    )

# ══════════════════════════════════════════════════════════════════════════════
#  24. ASR LANGUAGE vs QUESTION LANGUAGE
# ══════════════════════════════════════════════════════════════════════════════
section("24. Язык ASR транскриптов vs язык вопросов")


def detect_lang_simple(text: str) -> str:
    ru = len(re.findall(r"[а-яА-ЯёЁ]", str(text)))
    en = len(re.findall(r"[a-zA-Z]", str(text)))
    ar = len(re.findall(r"[\u0600-\u06FF]", str(text)))
    cn = len(re.findall(r"[\u4e00-\u9fff]", str(text)))
    if ar > max(en, ru, cn):
        return "arabic"
    if cn > max(en, ru, ar):
        return "chinese"
    if ru > en:
        return "ru"
    if en > ru:
        return "en"
    return "other"


asr_lang_data = []
for v, grp in asr.groupby("video_stem"):
    full_text = " ".join(grp.text.tolist())
    lang = detect_lang_simple(full_text)
    topic = video_to_topic.get(v)
    asr_lang_data.append({"video_stem": v, "asr_lang": lang, "topic": topic})

df_asr_lang = pd.DataFrame(asr_lang_data)
df_asr_lang_valid = df_asr_lang[df_asr_lang.topic.notna()]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
df_asr_lang_valid.asr_lang.value_counts().plot.pie(ax=ax, autopct="%1.0f%%")
ax.set_ylabel("")
ax.set_title("ASR transcript language distribution")

ax = axes[1]
topic_lang = (
    df_asr_lang_valid.groupby("topic")
    .asr_lang.apply(lambda x: x.value_counts(normalize=True).to_dict())
    .apply(pd.Series)
    .fillna(0)
)
# Only show if there are non-english languages
non_en_topics = topic_lang.drop(columns=["en"], errors="ignore")
non_en_topics = non_en_topics[non_en_topics.max(axis=1) > 0.05]
if len(non_en_topics) > 0:
    non_en_topics.plot.barh(stacked=True, ax=ax, colormap="Set2")
    ax.set_xlabel("Fraction")
    ax.set_title("Non-English ASR content by topic")
else:
    topic_lang_plot = topic_lang.sort_values("en", ascending=True)
    if "en" in topic_lang_plot.columns:
        topic_lang_plot.plot.barh(stacked=True, ax=ax, colormap="Set2")
    ax.set_xlabel("Fraction")
    ax.set_title("ASR language by topic")

fig.tight_layout()
save(fig, "23_asr_language")

note(
    "**Ключевой инсайт**: вопросы задаются на EN/RU, но ASR транскрипты "
    "могут содержать **арабский, урду, китайский** текст для language-learning топиков. "
    "Это создаёт cross-lingual gap — dense encoder должен уметь "
    "матчить EN/RU вопрос с non-EN транскриптом.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  25. OCR vs ASR COMPLEMENTARITY
# ══════════════════════════════════════════════════════════════════════════════
section("25. Комплементарность OCR и ASR")

# For each topic: does OCR contain words NOT in ASR?
print("Computing OCR-ASR complementarity …")
complementarity = []
for topic in sorted(train.topic.unique()):
    tvids = set(train[train.topic == topic].video_stem.unique())

    # Collect ASR words
    asr_words: set[str] = set()
    for v in tvids:
        if v in asr_by_video:
            asr_words.update(re.findall(r"[a-zA-Z]{3,}", asr_by_video[v].lower()))

    # Collect OCR words
    topic_ocr_df = ocr_valid[ocr_valid.video_id.isin(tvids)]
    ocr_words: set[str] = set()
    for t in topic_ocr_df.text:
        ocr_words.update(re.findall(r"[a-zA-Z]{3,}", str(t).lower()))

    ocr_only = ocr_words - asr_words
    overlap = ocr_words & asr_words

    complementarity.append(
        {
            "topic": topic,
            "asr_vocab": len(asr_words),
            "ocr_vocab": len(ocr_words),
            "ocr_unique": len(ocr_only),
            "overlap": len(overlap),
            "complement_ratio": len(ocr_only) / max(len(ocr_words), 1),
        }
    )

df_comp = pd.DataFrame(complementarity).sort_values("ocr_unique", ascending=True)

fig, ax = plt.subplots(figsize=(12, 9))
y = range(len(df_comp))
ax.barh(y, df_comp.overlap, color="#2ecc71", label="OCR ∩ ASR (shared)")
ax.barh(y, df_comp.ocr_unique, left=df_comp.overlap.to_numpy(), color="#e74c3c", label="OCR \\ ASR (unique to OCR)")
ax.set_yticks(y)
ax.set_yticklabels(df_comp.topic, fontsize=9)
ax.set_xlabel("Word count")
ax.set_title("OCR vocabulary: shared with ASR vs unique")
ax.legend()
fig.tight_layout()
save(fig, "24_ocr_asr_complementarity")

high_complement = df_comp[df_comp.ocr_unique > 200].sort_values("ocr_unique", ascending=False)
note(
    "**Топики где OCR добавляет уникальную лексику (не в ASR):**\n"
    + "".join(
        f"- `{r.topic}`: **{r.ocr_unique}** уникальных OCR слов "
        f"(из {r.ocr_vocab} всего, complement={r.complement_ratio * 100:.0f}%)\n"
        for _, r in high_complement.iterrows()
    )
    + "\n**Вывод**: для этих топиков OCR реально добавляет **новую информацию**, "
    "которой нет в аудио. Интеграция OCR в индекс повысит recall.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  26. QUESTION CLUSTERING (within topic)
# ══════════════════════════════════════════════════════════════════════════════
section("26. Кластеризация вопросов внутри топиков")

print("Clustering questions within topics …")

# Pick a few representative topics to cluster
cluster_topics = ["news", "learn-sketching", "travel-hawaii", "DIY", "sign-language", "sing-beatbox"]
cluster_results = []

for topic in cluster_topics:
    tq_topic = train_q[train_q.topic == topic].copy()
    if len(tq_topic) < 10:
        continue

    tfidf_c = TfidfVectorizer(max_features=500, stop_words="english")
    vecs = tfidf_c.fit_transform(tq_topic.question_en.fillna(""))

    n_clusters = min(5, len(tq_topic) // 3)
    if n_clusters < 2:
        continue

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    tq_topic["cluster"] = km.fit_predict(vecs)

    # Get top terms per cluster
    order = km.cluster_centers_.argsort()[:, ::-1]
    terms = tfidf_c.get_feature_names_out()

    note(f"\n### {topic} ({len(tq_topic)} questions, {n_clusters} clusters)\n")
    for ci in range(n_clusters):
        top_terms = [terms[idx] for idx in order[ci, :6]]
        n_in_cluster = (tq_topic.cluster == ci).sum()
        sample_q = tq_topic[tq_topic.cluster == ci].question_en.iloc[0][:120]
        cluster_results.append(
            {
                "topic": topic,
                "cluster": ci,
                "n_questions": n_in_cluster,
                "top_terms": ", ".join(top_terms),
            }
        )
        note(f'- **Cluster {ci}** ({n_in_cluster} qs): `{", ".join(top_terms)}`\n  - Example: *"{sample_q}"*\n')

note(
    "\n**Вывод**: внутри абстрактных топиков (`news`, `learn-sketching`) вопросы "
    "разбиваются на явные под-темы. Это значит, что даже при topic scoping "
    "нужна **семантическая** дифференциация внутри topic, а не просто фильтрация.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  27. GROUND-TRUTH FRAGMENT OVERLAP
# ══════════════════════════════════════════════════════════════════════════════
section("27. Перекрытие ground-truth фрагментов в одном видео")

# Do different questions share the same video segment?
overlap_data = []
for v, grp in train.groupby("video_stem"):
    if grp.question_id.nunique() < 2:
        continue
    questions = grp.question_id.unique()
    for i in range(len(questions)):
        for j in range(i + 1, len(questions)):
            f_i = grp[grp.question_id == questions[i]]
            f_j = grp[grp.question_id == questions[j]]
            for _, ri in f_i.iterrows():
                for _, rj in f_j.iterrows():
                    inter_start = max(ri.start, rj.start)
                    inter_end = min(ri.end, rj.end)
                    inter = max(0, inter_end - inter_start)
                    union = (ri.end - ri.start) + (rj.end - rj.start) - inter
                    if union > 0:
                        iou = inter / union
                        if iou > 0.1:
                            overlap_data.append(
                                {
                                    "video": v,
                                    "topic": ri.topic,
                                    "q1": questions[i],
                                    "q2": questions[j],
                                    "iou": iou,
                                }
                            )

df_gt_overlap = pd.DataFrame(overlap_data) if overlap_data else pd.DataFrame(columns=["video", "topic", "q1", "q2", "iou"])

if len(df_gt_overlap) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    df_gt_overlap.iou.hist(bins=40, ax=ax, color="indianred", edgecolor="white")
    ax.set_xlabel("IoU between fragments of different questions")
    ax.set_title(f"GT fragment overlap ({len(df_gt_overlap)} overlapping pairs)")

    ax = axes[1]
    topic_overlaps = df_gt_overlap.groupby("topic").iou.count().sort_values()
    topic_overlaps.plot.barh(ax=ax, color="indianred")
    ax.set_xlabel("Number of overlapping fragment pairs")
    ax.set_title("GT overlap by topic")

    fig.tight_layout()
    save(fig, "25_gt_overlap")

    high_iou = (df_gt_overlap.iou >= 0.5).sum()
    note(
        f"- **{len(df_gt_overlap)}** пар фрагментов (разные вопросы) пересекаются с IoU > 0.1\n"
        f"- **{high_iou}** пар с IoU >= 0.5 — фактически один и тот же сегмент отвечает "
        f"на разные вопросы\n\n"
        f"**Вывод**: один видео-сегмент может быть релевантен для **нескольких** вопросов. "
        f"Это хорошо для retrieval — даже приблизительный таймкод может дать hit.\n"
    )
else:
    note("Перекрытий GT фрагментов не обнаружено.\n")

# ══════════════════════════════════════════════════════════════════════════════
#  28. ASR SEGMENT LENGTH vs QUESTION COMPLEXITY
# ══════════════════════════════════════════════════════════════════════════════
section("28. Длина ASR сегментов и связь с retrieval")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
asr["seg_duration"] = asr.end - asr.start
asr.seg_duration.clip(upper=120).hist(bins=60, ax=ax, color="teal", edgecolor="white")
ax.set_xlabel("ASR segment duration (s)")
ax.set_title("ASR segment duration distribution")
ax.axvline(asr.seg_duration.median(), color="red", ls="--", label=f"median={asr.seg_duration.median():.1f}s")
ax.legend()

ax = axes[1]
asr["word_count"] = asr.text.str.split().str.len()
asr.word_count.clip(upper=300).hist(bins=60, ax=ax, color="darkcyan", edgecolor="white")
ax.set_xlabel("Words per ASR segment")
ax.set_title("ASR segment word count distribution")
ax.axvline(asr.word_count.median(), color="red", ls="--", label=f"median={asr.word_count.median():.0f}")
ax.legend()

fig.tight_layout()
save(fig, "26_asr_segments")

note(
    f"- Медианная длина ASR сегмента: **{asr.seg_duration.median():.1f}s**, "
    f"**{asr.word_count.median():.0f}** слов\n"
    f"- Средняя: **{asr.seg_duration.mean():.1f}s**, **{asr.word_count.mean():.0f}** слов\n\n"
    f"**Вывод**: ASR сегменты в среднем {asr.seg_duration.median():.0f}s — "
    f"это строительные блоки для фрагментов. Текущее окно 60s объединяет "
    f"~{60 / max(asr.seg_duration.median(), 1):.0f} сегментов в один фрагмент. "
    f"Слишком много → dilution, слишком мало → недостаточно контекста.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  29. ANSWER KEYWORD BRIDGE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
section("29. Answer keywords как мост между вопросом и ASR")

print("Computing answer-ASR bridge …")

bridge_data = []
for topic in sorted(train.topic.unique()):
    tq_topic = train_q[train_q.topic == topic]
    tvids = set(train[train.topic == topic].video_stem.unique())

    for _, row in tq_topic.iterrows():
        q_words = content_words(row.question_en)
        a_words = content_words(str(row.answer_en))
        asr_text = asr_by_video.get(row.video_stem, "")

        # Words in answer but NOT in question
        answer_unique = a_words - q_words
        # Of those, how many appear in ASR?
        bridge_words = {w for w in answer_unique if w in asr_text}

        bridge_data.append(
            {
                "topic": topic,
                "question_id": row.question_id,
                "q_words": len(q_words),
                "a_unique_words": len(answer_unique),
                "bridge_words": len(bridge_words),
                "bridge_ratio": len(bridge_words) / max(len(answer_unique), 1),
            }
        )

df_bridge = pd.DataFrame(bridge_data)
topic_bridge = (
    df_bridge.groupby("topic")
    .agg(
        avg_bridge=("bridge_words", "mean"),
        avg_bridge_ratio=("bridge_ratio", "mean"),
    )
    .sort_values("avg_bridge", ascending=True)
)

fig, ax = plt.subplots(figsize=(12, 9))
colors_br = ["#2ecc71" if v > 5 else "#f39c12" if v > 2 else "#e74c3c" for v in topic_bridge.avg_bridge.to_numpy()]
topic_bridge.avg_bridge.plot.barh(ax=ax, color=colors_br)
ax.set_xlabel("Mean bridge words (answer keywords found in ASR but not in question)")
ax.set_title("Answer → ASR bridge potential by topic")
fig.tight_layout()
save(fig, "27_answer_bridge")

high_bridge = topic_bridge[topic_bridge.avg_bridge > 5].sort_values("avg_bridge", ascending=False)
note(
    "**Топики где answer keywords работают как мост к ASR:**\n"
    + "".join(
        f"- `{t}`: avg **{r.avg_bridge:.1f}** bridge words/question (ratio={r.avg_bridge_ratio * 100:.0f}%)\n"
        for t, r in high_bridge.iterrows()
    )
    + "\nЭти слова есть в ответе и ASR, но **отсутствуют** в вопросе. "
    "Добавление их при индексации может замкнуть цепочку query→answer→ASR.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  30. SUMMARY DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
section("30. Summary: что проседает и что делать")

# Build composite table
summary_data = []
for topic in sorted(train.topic.unique()):
    tq_t = train_q[train_q.topic == topic]
    tt = train[train.topic == topic]
    iou_t = df_iou[(df_iou.window == 60) & (df_iou.topic == topic)] if "topic" in df_iou.columns else pd.DataFrame()

    row = {
        "topic": topic,
        "n_qs": len(tq_t),
        "n_vids": tt.video_file.nunique(),
        "visual%": int(tq_t.has_visual.mean() * 100) if "has_visual" in tq_t.columns else 0,
        "lex_ovlp%": int(df_overlap[df_overlap.topic == topic].overlap.mean() * 100),
        "iou_ceil%": int(iou_t.hit.mean() * 100) if len(iou_t) > 0 else 0,
        "ocr_rich": "Y" if topic in set(ocr_topic.nlargest(10, "avg_text_len").index) else "",
        "bridge_w": f"{df_bridge[df_bridge.topic == topic].bridge_words.mean():.1f}",
    }
    summary_data.append(row)

df_summary = pd.DataFrame(summary_data).sort_values("iou_ceil%")

note(
    "| Topic | Qs | Vids | Visual% | Lex% | IoU ceil% | OCR | Bridge |\n"
    "|---|---|---|---|---|---|---|---|\n"
    + "".join(
        f"| `{r.topic}` | {r.n_qs} | {r.n_vids} | {r['visual%']} | {r['lex_ovlp%']} | "
        f"{r['iou_ceil%']} | {r.ocr_rich} | {r.bridge_w} |\n"
        for _, r in df_summary.iterrows()
    )
)

note(
    textwrap.dedent("""\

    ### Итоговые рекомендации (обновлённые)

    **Tier 1 — Высокий impact, быстро внедрить:**
    1. **Topic scoping** — видео уникально принадлежат топикам, regex даёт 67% покрытия,
       embedding classifier поднимет до 90%. Это сразу сужает поиск в 20x.
    2. **Adaptive window** — IoU ceiling при 60s окне = ограничитель SR@K.
       Увеличение до 90s для learn-urdu/travel-turkey/playing-guitar добавит +5-8 пп потолка.
    3. **OCR интеграция** — для 3D-printing, news, learn-chinese, playing-piano
       OCR несёт уникальную лексику, которой нет в ASR.

    **Tier 2 — Средний impact, требует работы:**
    4. **Answer bridge enrichment** — для hiking, travel-*, cooking answer содержит
       5-15 слов-мостов к ASR. Offline аугментация индекса.
    5. **Cross-lingual alignment** — learn-arabic/urdu/chinese имеют non-EN ASR,
       а вопросы на EN/RU. Нужен multilingual dense encoder.
    6. **Sub-topic routing** — внутри абстрактных топиков (news, learn-sketching)
       есть 3-5 под-кластеров. Routing к под-кластеру ускорит поиск.

    **Tier 3 — Низкий impact, nice-to-have:**
    7. **Spelling correction** — 24% теста с опечатками, char-trigrams помогают частично.
    8. **Multi-scale fragments** — merge 30s + 60s + 120s фрагментов для лучшего покрытия.
    """)
)

# ══════════════════════════════════════════════════════════════════════════════
#  31. WHISPER TINY vs PARAKEET ASR COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
section("31. Whisper Tiny (организаторы) vs Parakeet TDT (наш ASR)")

print("Comparing Whisper vs Parakeet ASR …")

whisper["seg_duration"] = whisper["end"] - whisper["start"]
whisper["word_count"] = whisper.text.str.split().str.len()

w_per_video = whisper.groupby("video_stem").agg(
    w_segments=("text", "count"),
    w_total_words=("word_count", "sum"),
    w_total_chars=("text", lambda x: x.str.len().sum()),
    w_avg_seg_dur=("seg_duration", "mean"),
)

p_per_video = asr.groupby("video_stem").agg(
    p_segments=("text", "count"),
    p_total_words=("text", lambda x: x.str.split().str.len().sum()),
    p_total_chars=("text", lambda x: x.str.len().sum()),
    p_avg_seg_dur=("end", lambda x: (x - asr.loc[x.index, "start"]).mean()),
)

comp = w_per_video.join(p_per_video, how="outer")
comp["topic"] = comp.index.map(video_to_topic)
comp_valid = comp[comp.topic.notna()].copy()

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0, 0]
ax.scatter(
    comp_valid.w_total_words,
    comp_valid.p_total_words,
    alpha=0.5,
    c="steelblue",
    s=20,
)
max_w = max(comp_valid.w_total_words.max(), comp_valid.p_total_words.max())
ax.plot([0, max_w], [0, max_w], "r--", alpha=0.5, label="y=x")
ax.set_xlabel("Whisper Tiny words/video")
ax.set_ylabel("Parakeet TDT words/video")
ax.set_title("Total words per video: Whisper vs Parakeet")
ax.legend()

ax = axes[0, 1]
topic_w = comp_valid.groupby("topic").w_total_words.mean().sort_values()
topic_p = comp_valid.groupby("topic").p_total_words.mean()
x_pos = range(len(topic_w))
ax.barh(x_pos, topic_w.values, height=0.4, color="#3498db", alpha=0.8, label="Whisper")
ax.barh(
    [x + 0.4 for x in x_pos],
    [topic_p.get(t, 0) for t in topic_w.index],
    height=0.4,
    color="#e74c3c",
    alpha=0.8,
    label="Parakeet",
)
ax.set_yticks([x + 0.2 for x in x_pos])
ax.set_yticklabels(topic_w.index, fontsize=8)
ax.set_xlabel("Avg words / video")
ax.set_title("ASR word count by topic")
ax.legend()

ax = axes[1, 0]
ax.hist(
    comp_valid.w_avg_seg_dur.dropna().clip(upper=15),
    bins=40,
    alpha=0.6,
    color="#3498db",
    label="Whisper",
    edgecolor="white",
)
ax.hist(
    comp_valid.p_avg_seg_dur.dropna().clip(upper=60),
    bins=40,
    alpha=0.6,
    color="#e74c3c",
    label="Parakeet",
    edgecolor="white",
)
ax.set_xlabel("Avg segment duration (s)")
ax.set_title("Segment granularity: Whisper (fine) vs Parakeet (coarse)")
ax.legend()

ax = axes[1, 1]
comp_valid["ratio"] = comp_valid.w_total_words / comp_valid.p_total_words.clip(lower=1)
topic_ratio = comp_valid.groupby("topic").ratio.mean().sort_values()
colors_r = ["#e74c3c" if v < 0.8 else "#f39c12" if v < 1.2 else "#2ecc71" for v in topic_ratio.to_numpy()]
topic_ratio.plot.barh(ax=ax, color=colors_r)
ax.axvline(1.0, color="black", ls="--", alpha=0.5)
ax.set_xlabel("Whisper / Parakeet word ratio")
ax.set_title("Word ratio by topic (>1 = Whisper has more)")

fig.tight_layout()
save(fig, "28_whisper_vs_parakeet")

w_total = int(whisper.word_count.sum())
p_total = int(asr.text.str.split().str.len().sum())
note(
    f"| Метрика | Whisper Tiny | Parakeet TDT |\n"
    f"|---|---|---|\n"
    f"| Всего сегментов | {len(whisper):,} | {len(asr):,} |\n"
    f"| Всего слов | {w_total:,} | {p_total:,} |\n"
    f"| Видео покрыто | {whisper.video_stem.nunique()} | {asr.video_stem.nunique()} |\n"
    f"| Ср. длина сегмента | {whisper.seg_duration.mean():.1f}s | "
    f"{(asr.end - asr.start).mean():.1f}s |\n"
    f"| Ср. слов/сегмент | {whisper.word_count.mean():.0f} | "
    f"{asr.text.str.split().str.len().mean():.0f} |\n\n"
    "**Ключевое различие**: Whisper Tiny нарезает ~3-5s сегменты (75k штук), "
    "Parakeet — ~30s (12k). Whisper даёт больше слов в целом, "
    "но Parakeet работает с крупными контекстными блоками.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  32. WHISPER LEXICAL OVERLAP WITH QUESTIONS
# ══════════════════════════════════════════════════════════════════════════════
section("32. Whisper vs Parakeet: лексическое перекрытие с вопросами")

print("Computing Whisper lexical overlap …")

whisper_by_video: dict[str, str] = {}
for v, grp in whisper.groupby("video_stem"):
    whisper_by_video[str(v)] = " ".join(grp.text.tolist()).lower()

overlap_w: list[dict[str, object]] = []
overlap_p: list[dict[str, object]] = []
for _, row in train_q.iterrows():
    q_words = content_words(row.question_en)
    if not q_words:
        continue
    v = row.video_stem

    w_text = whisper_by_video.get(v, "")
    p_text = asr_by_video.get(v, "")

    w_hits = sum(1 for w in q_words if w in w_text)
    p_hits = sum(1 for w in q_words if w in p_text)
    n = len(q_words)

    overlap_w.append({"topic": row.topic, "overlap": w_hits / n})
    overlap_p.append({"topic": row.topic, "overlap": p_hits / n})

df_ow = pd.DataFrame(overlap_w)
df_op = pd.DataFrame(overlap_p)

topic_ow = df_ow.groupby("topic").overlap.mean().sort_values() * 100
topic_op = df_op.groupby("topic").overlap.mean() * 100

fig, ax = plt.subplots(figsize=(14, 9))
y = range(len(topic_ow))
ax.barh(
    [yi - 0.2 for yi in y],
    topic_ow.values,
    height=0.4,
    color="#3498db",
    label="Whisper Tiny",
)
ax.barh(
    [yi + 0.2 for yi in y],
    [topic_op.get(t, 0) for t in topic_ow.index],
    height=0.4,
    color="#e74c3c",
    label="Parakeet TDT",
)
ax.set_yticks(y)
ax.set_yticklabels(topic_ow.index, fontsize=9)
ax.set_xlabel("Mean word overlap (%)")
ax.set_title("Question → ASR lexical overlap: Whisper vs Parakeet")
ax.legend()
fig.tight_layout()
save(fig, "29_whisper_parakeet_overlap")

# Compute deltas
delta_topics = []
for t in topic_ow.index:
    w_val = topic_ow[t]
    p_val = topic_op.get(t, 0)
    delta_topics.append({"topic": t, "whisper": w_val, "parakeet": p_val, "delta": w_val - p_val})

df_delta = pd.DataFrame(delta_topics).sort_values("delta", ascending=False)
whisper_better = df_delta[df_delta.delta > 2]
parakeet_better = df_delta[df_delta.delta < -2]

note(
    "**Топики где Whisper Tiny даёт лучший overlap чем Parakeet:**\n"
    + "".join(
        f"- `{r.topic}`: Whisper={r.whisper:.1f}% vs Parakeet={r.parakeet:.1f}% (+{r.delta:.1f}пп)\n"
        for _, r in whisper_better.iterrows()
    )
    + "\n**Топики где Parakeet лучше:**\n"
    + "".join(
        f"- `{r.topic}`: Parakeet={r.parakeet:.1f}% vs Whisper={r.whisper:.1f}% (+{-r.delta:.1f}пп)\n"
        for _, r in parakeet_better.iterrows()
    )
    + "\n**Вывод**: оба ASR дают сравнимый lexical overlap. "
    "Разница в сегментации (3s vs 30s) влияет на **качество таймкодов** (IoU), "
    "а не на лексику. Whisper Tiny сегменты точнее для timestamp alignment.\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  33. WHISPER LANGUAGE CONTENT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
section("33. Языковой состав Whisper транскриптов")


def lang_fracs(text: str) -> dict[str, float]:
    t = str(text)
    en = len(re.findall(r"[a-zA-Z]", t))
    ru = len(re.findall(r"[а-яА-ЯёЁ]", t))
    ar = len(re.findall(r"[\u0600-\u06FF]", t))
    cn = len(re.findall(r"[\u4e00-\u9fff]", t))
    total = max(en + ru + ar + cn, 1)
    return {"en%": en / total * 100, "ru%": ru / total * 100, "ar%": ar / total * 100, "cn%": cn / total * 100}


whisper_lang_data: list[dict[str, object]] = []
for v, grp in whisper.groupby("video_stem"):
    full_text = " ".join(grp.text.tolist())
    fracs = lang_fracs(full_text)
    topic = video_to_topic.get(str(v))
    whisper_lang_data.append({"video_stem": str(v), "topic": topic, **fracs})

df_wlang = pd.DataFrame(whisper_lang_data)
df_wlang_valid = df_wlang[df_wlang.topic.notna()]

topic_lang_w = df_wlang_valid.groupby("topic")[["en%", "ru%", "ar%", "cn%"]].mean()
non_en = topic_lang_w[topic_lang_w[["ru%", "ar%", "cn%"]].max(axis=1) > 1].sort_values("en%", ascending=True)

if len(non_en) > 0:
    fig, ax = plt.subplots(figsize=(12, max(4, len(non_en) * 0.6)))
    non_en[["en%", "ru%", "ar%", "cn%"]].plot.barh(stacked=True, ax=ax, colormap="Set2")
    ax.set_xlabel("Language fraction (%)")
    ax.set_title("Whisper transcript language composition (topics with non-EN content)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "30_whisper_language")

    note(
        "**Топики с non-English контентом в Whisper транскриптах:**\n"
        + "".join(
            f"- `{t}`: EN={r['en%']:.0f}% RU={r['ru%']:.0f}% AR={r['ar%']:.0f}% CN={r['cn%']:.0f}%\n"
            for t, r in non_en.iterrows()
        )
        + "\n**Вывод**: `cooking-tutorials` содержит 6% китайских символов (видео с азиатской кухней), "
        "`travel-brazil` — 4% русских (видео на португальском, распознано как русский), "
        "`learn-arabic/urdu` — арабский/урду контент. "
        "Это **cross-lingual challenge**: вопросы на EN/RU, а ASR содержит другие языки.\n"
    )
else:
    note("Все Whisper транскрипты преимущественно на английском.\n")

# ══════════════════════════════════════════════════════════════════════════════
#  34. WHISPER SEGMENT ALIGNMENT WITH GT FRAGMENTS
# ══════════════════════════════════════════════════════════════════════════════
section("34. Точность Whisper сегментов: alignment с GT фрагментами")

print("Computing Whisper segment alignment …")

# How many Whisper segments fall within each GT fragment?
alignment_data: list[dict[str, object]] = []
for topic in sorted(train.topic.unique()):
    tt = train[train.topic == topic]
    for _, row in tt.iterrows():
        v = row.video_stem
        gt_start, gt_end = row.start, row.end
        v_whisper = whisper[whisper.video_stem == v]
        # Count segments that overlap with GT
        overlap_mask = (v_whisper.end > gt_start) & (v_whisper.start < gt_end)
        n_segs = int(overlap_mask.sum())
        total_words = int(v_whisper[overlap_mask].word_count.sum()) if n_segs > 0 else 0
        alignment_data.append(
            {
                "topic": topic,
                "duration": gt_end - gt_start,
                "whisper_segs": n_segs,
                "whisper_words": total_words,
            }
        )

df_align = pd.DataFrame(alignment_data)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.scatter(df_align.duration, df_align.whisper_words, alpha=0.2, s=10, c="teal")
ax.set_xlabel("GT fragment duration (s)")
ax.set_ylabel("Whisper words in fragment")
ax.set_title("Whisper content volume vs GT fragment length")

ax = axes[1]
topic_density_raw = df_align.groupby("topic").apply(lambda g: g.whisper_words.sum() / max(g.duration.sum(), 1) * 60)
topic_density = topic_density_raw.sort_values()  # type: ignore[call-overload]
topic_density.plot.barh(ax=ax, color="teal")
ax.set_xlabel("Whisper words / minute of GT content")
ax.set_title("Whisper transcript density within GT fragments")

fig.tight_layout()
save(fig, "31_whisper_alignment")

sparse_whisper = topic_density[topic_density < topic_density.median()]
note(
    f"- В среднем **{df_align.whisper_words.mean():.0f}** слов Whisper на GT фрагмент\n"
    f"- В среднем **{df_align.whisper_segs.mean():.1f}** Whisper сегментов на GT фрагмент\n\n"
    "**Топики с наименьшей Whisper плотностью внутри GT** (words/min):\n"
    + "".join(f"- `{t}`: {v:.0f} words/min\n" for t, v in sparse_whisper.items())
    + "\n**Вывод**: для топиков с низкой плотностью (мало речи в GT интервале) "
    "ASR даёт мало текста для retrieval — нужны альтернативные сигналы (OCR, visual).\n"
)

# ══════════════════════════════════════════════════════════════════════════════
#  35-38. WHISPERX LARGE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
if has_whisper_large:
    whisper_tiny_text = build_text_by_video(whisper)
    whisper_large_text = build_text_by_video(whisper_large)

    # ── 35. Corpus-scale comparison ──────────────────────────────────────────
    section("35. WhisperX Large vs Whisper Tiny / Parakeet: корпусные различия")

    print("Comparing WhisperX Large against existing ASR bundles …")

    wt_per_video = build_per_video_stats(whisper, "wt")
    wl_per_video = build_per_video_stats(whisper_large, "wl")
    p_per_video = build_per_video_stats(asr, "p")

    comp_large = wt_per_video.join(wl_per_video, how="outer").join(p_per_video, how="outer")
    comp_large["topic"] = comp_large.index.map(video_to_topic)
    comp_large_valid = comp_large[comp_large.topic.notna()].copy()

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    ax = axes[0, 0]
    scatter_tiny_large = comp_large_valid.dropna(subset=["wt_total_words", "wl_total_words"])
    ax.scatter(
        scatter_tiny_large.wt_total_words,
        scatter_tiny_large.wl_total_words,
        alpha=0.45,
        c="#2980b9",
        s=22,
    )
    max_tiny_large = float(scatter_tiny_large[["wt_total_words", "wl_total_words"]].max().max())
    ax.plot([0, max_tiny_large], [0, max_tiny_large], "r--", alpha=0.5, label="y=x")
    ax.set_xlabel("Whisper Tiny words/video")
    ax.set_ylabel("WhisperX Large words/video")
    ax.set_title("Text volume per video: Tiny vs Large")
    ax.legend()

    ax = axes[0, 1]
    scatter_parakeet_large = comp_large_valid.dropna(subset=["p_total_words", "wl_total_words"])
    ax.scatter(
        scatter_parakeet_large.p_total_words,
        scatter_parakeet_large.wl_total_words,
        alpha=0.45,
        c="#16a085",
        s=22,
    )
    max_parakeet_large = float(scatter_parakeet_large[["p_total_words", "wl_total_words"]].max().max())
    ax.plot([0, max_parakeet_large], [0, max_parakeet_large], "r--", alpha=0.5, label="y=x")
    ax.set_xlabel("Parakeet words/video")
    ax.set_ylabel("WhisperX Large words/video")
    ax.set_title("Text volume per video: Parakeet vs Large")
    ax.legend()

    ax = axes[1, 0]
    ax.hist(
        comp_large_valid.wt_avg_seg_dur.dropna().clip(upper=20),
        bins=40,
        alpha=0.55,
        color="#3498db",
        label="Whisper Tiny",
        edgecolor="white",
    )
    ax.hist(
        comp_large_valid.wl_avg_seg_dur.dropna().clip(upper=40),
        bins=40,
        alpha=0.55,
        color="#2ecc71",
        label="WhisperX Large",
        edgecolor="white",
    )
    ax.hist(
        comp_large_valid.p_avg_seg_dur.dropna().clip(upper=60),
        bins=40,
        alpha=0.45,
        color="#e74c3c",
        label="Parakeet",
        edgecolor="white",
    )
    ax.set_xlabel("Average segment duration per video (s)")
    ax.set_title("Segment granularity across ASR sources")
    ax.legend()

    ax = axes[1, 1]
    topic_wt_words = comp_large_valid.groupby("topic").wt_total_words.mean()
    topic_wl_words = comp_large_valid.groupby("topic").wl_total_words.mean()
    topic_p_words = comp_large_valid.groupby("topic").p_total_words.mean()
    topic_order = topic_wl_words.sort_values().index.tolist()
    y = np.arange(len(topic_order))
    ax.barh(
        y - 0.25,
        [topic_wt_words.get(topic, 0.0) for topic in topic_order],
        height=0.25,
        color="#3498db",
        label="Whisper Tiny",
    )
    ax.barh(
        y,
        [topic_wl_words.get(topic, 0.0) for topic in topic_order],
        height=0.25,
        color="#2ecc71",
        label="WhisperX Large",
    )
    ax.barh(
        y + 0.25,
        [topic_p_words.get(topic, 0.0) for topic in topic_order],
        height=0.25,
        color="#e74c3c",
        label="Parakeet",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(topic_order, fontsize=8)
    ax.set_xlabel("Average words / video")
    ax.set_title("ASR text volume by topic")
    ax.legend(loc="lower right")

    fig.tight_layout()
    save(fig, "32_whisperx_large_vs_existing")

    wt_total_words = int(whisper.word_count.sum())
    wl_total_words = int(whisper_large.word_count.sum())
    p_total_words = int(asr.word_count.sum())
    note(
        f"| Метрика | Whisper Tiny | WhisperX Large | Parakeet |\n"
        f"|---|---|---|---|\n"
        f"| Всего сегментов | {len(whisper):,} | {len(whisper_large):,} | {len(asr):,} |\n"
        f"| Всего слов | {wt_total_words:,} | {wl_total_words:,} | {p_total_words:,} |\n"
        "| Видео покрыто | "
        f"{whisper.video_stem.nunique()} | {whisper_large.video_stem.nunique()} | {asr.video_stem.nunique()} |\n"
        "| Ср. длина сегмента | "
        f"{whisper.seg_duration.mean():.1f}s | {whisper_large.seg_duration.mean():.1f}s | {asr.seg_duration.mean():.1f}s |\n"
        "| Ср. слов/сегмент | "
        f"{whisper.word_count.mean():.1f} | {whisper_large.word_count.mean():.1f} | {asr.word_count.mean():.1f} |\n\n"
        f"**Относительно Whisper Tiny**: WhisperX Large даёт **{wl_total_words / max(wt_total_words, 1):.2f}x** текста. "
        f"**Относительно Parakeet**: **{wl_total_words / max(p_total_words, 1):.2f}x** текста. "
        "По сравнению с графиками `28–31` это уже не просто смена сегментации, "
        "а замена ASR-источника на более насыщенный текстом корпус.\n"
    )

    # ── 36. Lexical overlap proxy ────────────────────────────────────────────
    section("36. WhisperX Large: lexical overlap с вопросами")

    overlap_wt_large = compute_question_overlap_by_topic(whisper_tiny_text, train_q)
    overlap_wl_large = compute_question_overlap_by_topic(whisper_large_text, train_q)
    overlap_p_large = compute_question_overlap_by_topic(asr_by_video, train_q)

    topic_overlap_wt = overlap_wt_large.groupby("topic").overlap.mean() * 100
    topic_overlap_wl = overlap_wl_large.groupby("topic").overlap.mean() * 100
    topic_overlap_p = overlap_p_large.groupby("topic").overlap.mean() * 100
    overlap_order = topic_overlap_wl.sort_values().index.tolist()

    fig, ax = plt.subplots(figsize=(14, 10))
    y = np.arange(len(overlap_order))
    ax.barh(
        y - 0.25,
        [topic_overlap_wt.get(topic, 0.0) for topic in overlap_order],
        height=0.25,
        color="#3498db",
        label="Whisper Tiny",
    )
    ax.barh(
        y,
        [topic_overlap_wl.get(topic, 0.0) for topic in overlap_order],
        height=0.25,
        color="#2ecc71",
        label="WhisperX Large",
    )
    ax.barh(
        y + 0.25,
        [topic_overlap_p.get(topic, 0.0) for topic in overlap_order],
        height=0.25,
        color="#e74c3c",
        label="Parakeet",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(overlap_order, fontsize=8)
    ax.set_xlabel("Mean question → transcript overlap (%)")
    ax.set_title("WhisperX Large vs existing ASR: lexical overlap proxy")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "33_whisperx_large_overlap")

    delta_large_vs_tiny = (topic_overlap_wl - topic_overlap_wt).sort_values(ascending=False)
    delta_large_vs_parakeet = (topic_overlap_wl - topic_overlap_p).sort_values(ascending=False)
    zero_share_tiny = (overlap_wt_large.overlap == 0).mean() * 100
    zero_share_large = (overlap_wl_large.overlap == 0).mean() * 100
    zero_share_parakeet = (overlap_p_large.overlap == 0).mean() * 100

    note(
        f"- Доля вопросов с **нулевым lexical overlap**: Whisper Tiny={zero_share_tiny:.1f}%, "
        f"WhisperX Large={zero_share_large:.1f}%, Parakeet={zero_share_parakeet:.1f}%\n\n"
        "**Топики, где WhisperX Large сильнее Whisper Tiny:**\n"
        + "".join(f"- `{topic}`: +{value:.1f} пп\n" for topic, value in delta_large_vs_tiny.head(5).items())
        + "\n**Топики, где WhisperX Large сильнее Parakeet:**\n"
        + "".join(f"- `{topic}`: +{value:.1f} пп\n" for topic, value in delta_large_vs_parakeet.head(5).items())
        + "\n**Топики, где WhisperX Large проигрывает Parakeet:**\n"
        + "".join(f"- `{topic}`: {value:.1f} пп\n" for topic, value in delta_large_vs_parakeet.tail(5).items())
        + "\n**Интерпретация**: это тот же proxy, что и на картинке `29`, "
        "но теперь видно, где большой Whisper реально закрывает лексику вопроса, "
        "а где выигрыша нет и качество retrieval будет упираться не в ASR, а в windowing / rerank / визуальные сигналы.\n"
    )

    # ── 37. GT alignment ─────────────────────────────────────────────────────
    section("37. WhisperX Large: плотность текста внутри GT фрагментов")

    align_wt = compute_alignment_by_fragment(whisper, train)
    align_wl = compute_alignment_by_fragment(whisper_large, train)
    align_p = compute_alignment_by_fragment(asr, train)

    topic_align_wt = summarize_alignment(align_wt)
    topic_align_wl = summarize_alignment(align_wl)
    topic_align_p = summarize_alignment(align_p)
    align_order = topic_align_wl.words_per_min.sort_values().index.tolist()

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    ax = axes[0, 0]
    y = np.arange(len(align_order))
    ax.barh(
        y - 0.25,
        [topic_align_wt.words_per_min.get(topic, 0.0) for topic in align_order],
        height=0.25,
        color="#3498db",
        label="Whisper Tiny",
    )
    ax.barh(
        y,
        [topic_align_wl.words_per_min.get(topic, 0.0) for topic in align_order],
        height=0.25,
        color="#2ecc71",
        label="WhisperX Large",
    )
    ax.barh(
        y + 0.25,
        [topic_align_p.words_per_min.get(topic, 0.0) for topic in align_order],
        height=0.25,
        color="#e74c3c",
        label="Parakeet",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(align_order, fontsize=8)
    ax.set_xlabel("Words / minute inside GT fragments")
    ax.set_title("Transcript density within GT")
    ax.legend(loc="lower right")

    ax = axes[0, 1]
    delta_density_tiny = (topic_align_wl.words_per_min - topic_align_wt.words_per_min).sort_values()
    delta_density_tiny.plot.barh(
        ax=ax,
        color=["#e74c3c" if value < 0 else "#2ecc71" for value in delta_density_tiny.to_numpy()],
    )
    ax.axvline(0, color="black", ls="--", alpha=0.5)
    ax.set_xlabel("WhisperX Large - Whisper Tiny (words/min)")
    ax.set_title("GT density delta vs Whisper Tiny")

    ax = axes[1, 0]
    ax.barh(
        y - 0.25,
        [topic_align_wt.zero_share.get(topic, 0.0) for topic in align_order],
        height=0.25,
        color="#3498db",
        label="Whisper Tiny",
    )
    ax.barh(
        y,
        [topic_align_wl.zero_share.get(topic, 0.0) for topic in align_order],
        height=0.25,
        color="#2ecc71",
        label="WhisperX Large",
    )
    ax.barh(
        y + 0.25,
        [topic_align_p.zero_share.get(topic, 0.0) for topic in align_order],
        height=0.25,
        color="#e74c3c",
        label="Parakeet",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(align_order, fontsize=8)
    ax.set_xlabel("GT fragments with zero transcript words (%)")
    ax.set_title("Silence / miss rate inside GT")

    ax = axes[1, 1]
    ax.barh(
        y - 0.25,
        [topic_align_wt.mean_segments.get(topic, 0.0) for topic in align_order],
        height=0.25,
        color="#3498db",
        label="Whisper Tiny",
    )
    ax.barh(
        y,
        [topic_align_wl.mean_segments.get(topic, 0.0) for topic in align_order],
        height=0.25,
        color="#2ecc71",
        label="WhisperX Large",
    )
    ax.barh(
        y + 0.25,
        [topic_align_p.mean_segments.get(topic, 0.0) for topic in align_order],
        height=0.25,
        color="#e74c3c",
        label="Parakeet",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(align_order, fontsize=8)
    ax.set_xlabel("Mean overlapping ASR segments per GT fragment")
    ax.set_title("Fragmentation inside GT")

    fig.tight_layout()
    save(fig, "34_whisperx_large_alignment")

    delta_density_parakeet = (topic_align_wl.words_per_min - topic_align_p.words_per_min).sort_values(ascending=False)
    note(
        f"- Среднее слов в GT фрагменте: Whisper Tiny={align_wt.words.mean():.1f}, "
        f"WhisperX Large={align_wl.words.mean():.1f}, Parakeet={align_p.words.mean():.1f}\n"
        f"- Средняя доля GT без слов: Whisper Tiny={align_wt.words.eq(0).mean() * 100:.1f}%, "
        f"WhisperX Large={align_wl.words.eq(0).mean() * 100:.1f}%, "
        f"Parakeet={align_p.words.eq(0).mean() * 100:.1f}%\n\n"
        "**Наибольший выигрыш WhisperX Large по плотности против Whisper Tiny:**\n"
        + "".join(
            f"- `{topic}`: +{value:.0f} words/min\n"
            for topic, value in delta_density_tiny.sort_values(ascending=False).head(5).items()
        )
        + "\n**Наибольший выигрыш WhisperX Large по плотности против Parakeet:**\n"
        + "".join(f"- `{topic}`: +{value:.0f} words/min\n" for topic, value in delta_density_parakeet.head(5).items())
        + "\n**Вывод**: график `31` раньше показывал, сколько слов даёт Whisper Tiny внутри GT. "
        "Теперь видно, меняет ли WhisperX Large сам retrieval ceiling: если растёт `words/min` и падает `zero_share`, "
        "улучшение ASR реально увеличивает шанс попасть в релевантный фрагмент, а не просто раздувает общий объём текста.\n"
    )

    # ── 38. Language composition ─────────────────────────────────────────────
    section("38. WhisperX Large: языковой сдвиг относительно Whisper Tiny")

    tiny_lang_rows: list[dict[str, object]] = []
    for video_stem, group in whisper.groupby("video_stem"):
        fractions = lang_fracs(" ".join(group.text.tolist()))
        tiny_lang_rows.append({"video_stem": str(video_stem), "topic": video_to_topic.get(str(video_stem)), **fractions})

    large_lang_rows: list[dict[str, object]] = []
    for video_stem, group in whisper_large.groupby("video_stem"):
        fractions = lang_fracs(" ".join(group.text.tolist()))
        large_lang_rows.append({"video_stem": str(video_stem), "topic": video_to_topic.get(str(video_stem)), **fractions})

    tiny_lang = pd.DataFrame(tiny_lang_rows)
    large_lang = pd.DataFrame(large_lang_rows)
    tiny_topic_lang = tiny_lang.groupby("topic")[["en%", "ru%", "ar%", "cn%"]].mean()
    large_topic_lang = large_lang.groupby("topic")[["en%", "ru%", "ar%", "cn%"]].mean()
    non_en_tiny = tiny_topic_lang[["ru%", "ar%", "cn%"]].sum(axis=1)
    non_en_large = large_topic_lang[["ru%", "ar%", "cn%"]].sum(axis=1)
    lang_delta = (non_en_large - non_en_tiny).dropna().sort_values()
    lang_topics = lang_delta[lang_delta.abs() > 1].index.tolist()
    if not lang_topics:
        lang_topics = lang_delta.abs().sort_values(ascending=False).head(10).index.tolist()

    fig, axes = plt.subplots(1, 2, figsize=(15, max(5, len(lang_topics) * 0.45)))

    ax = axes[0]
    large_topic_lang.loc[lang_topics][["en%", "ru%", "ar%", "cn%"]].plot.barh(
        stacked=True,
        ax=ax,
        colormap="Set2",
    )
    ax.set_xlabel("Language fraction (%)")
    ax.set_title("WhisperX Large language composition")
    ax.legend(loc="lower right")

    ax = axes[1]
    lang_delta.loc[lang_topics].plot.barh(
        ax=ax,
        color=["#e74c3c" if value < 0 else "#2ecc71" for value in lang_delta.loc[lang_topics].to_numpy()],
    )
    ax.axvline(0, color="black", ls="--", alpha=0.5)
    ax.set_xlabel("Non-English share delta vs Whisper Tiny (pp)")
    ax.set_title("Where WhisperX Large shifts language balance")

    fig.tight_layout()
    save(fig, "35_whisperx_large_language")

    note(
        "**Топики с крупнейшим non-English сдвигом в WhisperX Large:**\n"
        + "".join(f"- `{topic}`: {value:+.1f} пп\n" for topic, value in lang_delta.sort_values(ascending=False).head(5).items())
        + "\n**Топики, где non-English доля снижается:**\n"
        + "".join(f"- `{topic}`: {value:+.1f} пп\n" for topic, value in lang_delta.head(5).items())
        + "\n**Интерпретация**: если Large вытаскивает больше RU/AR/CN символов в multilingual топиках, "
        "значит он меньше англифицирует речь и лучше сохраняет исходный язык. Для retrieval это двояко: "
        "растёт верность ASR, но усиливается потребность в multilingual dense encoder и cross-lingual query matching.\n"
    )
else:
    section("35. WhisperX Large анализ")
    note(
        "`dataset/transcripts_large.pkl` не найден, поэтому расширенный блок `WhisperX Large` пропущен. "
        "Сначала запустите `uv run python run_whisperx_large_asr.py`, затем пересоберите EDA.\n"
    )

# ══════════════════════════════════════════════════════════════════════════════
#  SAVE REPORT
# ══════════════════════════════════════════════════════════════════════════════
report_path = ROOT / "eda" / "REPORT.md"
report_path.write_text("\n".join(report_lines), encoding="utf-8")
print(f"\nDone! Report → {report_path}")
print(f"Figures → {FIG}/")
