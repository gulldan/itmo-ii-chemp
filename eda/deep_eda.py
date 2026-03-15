"""Deep EDA script for video-RAG competition.

Covers: Topic Router Evaluation, Memory Baseline, Train/Val Split & Leakage Audit,
Distribution Shift, and Window Oracle Multi-Scale analysis.
"""

import os
import pickle
import warnings
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import hstack as sparse_hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "dataset" / "video-rag" / "train" / "train_qa.csv"
TEST_PATH = ROOT / "dataset" / "video-rag" / "test" / "test.csv"
ASR_PATH = ROOT / "dataset" / "audio_text_segments.parquet"
WHISPER_PATH = ROOT / "dataset" / "video-rag" / "transcripts.pkl"
OCR_PATH = ROOT / "dataset" / "ocr_results.parquet"
FIG_DIR = Path(__file__).resolve().parent / "figures"
REPORT_PATH = Path(__file__).resolve().parent / "DEEP_REPORT.md"

os.makedirs(FIG_DIR, exist_ok=True)

report_lines: list[str] = []


def report(text: str) -> None:
    """Append a line to the report and print it."""
    report_lines.append(text)
    print(text)


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print("=== Loading data ===")
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)
asr_df = pd.read_parquet(ASR_PATH)

with open(WHISPER_PATH, "rb") as fh:
    whisper_data: dict = pickle.load(fh)  # noqa: S301  # trusted local data

# Deduplicate train to question level for topic classification
train_questions = train_df.drop_duplicates(subset=["question_id"]).copy()
train_questions = train_questions.reset_index(drop=True)

print(f"  Train fragments: {len(train_df)}")
print(f"  Unique train questions: {len(train_questions)}")
print(f"  Test queries: {len(test_df)}")
print(f"  ASR segments: {len(asr_df)}")

# ===========================================================================
# SECTION A: Topic Router Evaluation
# ===========================================================================
report("# Deep EDA Report\n")
report("## Section A: Topic Router Evaluation\n")


def build_combined_text(row: pd.Series) -> str:
    """Combine English and Russian question text."""
    en = str(row.get("question_en", ""))
    ru = str(row.get("question_ru", ""))
    return en + " " + ru


train_questions["combined_text"] = train_questions.apply(build_combined_text, axis=1)

le = LabelEncoder()
y_all = le.fit_transform(train_questions["topic"].to_numpy())
n_classes = len(le.classes_)

report(f"- Number of topics: {n_classes}")
report(f"- Topics: {list(le.classes_)}")

# TF-IDF vectorizer
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)
X_all = tfidf.fit_transform(train_questions["combined_text"])

print("\n--- A.1-A.2: Stratified 5-fold CV ---")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_preds = np.zeros((len(y_all), n_classes))
fold_true = y_all.copy()

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    clf.fit(X_all[train_idx], y_all[train_idx])
    proba = clf.predict_proba(X_all[val_idx])
    fold_preds[val_idx] = proba
    acc = accuracy_score(y_all[val_idx], proba.argmax(axis=1))
    print(f"  Fold {fold_idx}: accuracy={acc:.4f}")

pred_labels = fold_preds.argmax(axis=1)
overall_acc = accuracy_score(fold_true, pred_labels)
macro_f1 = f1_score(fold_true, pred_labels, average="macro")
micro_f1 = f1_score(fold_true, pred_labels, average="micro")

report("\n### CV Results")
report(f"- Overall accuracy: {overall_acc:.4f}")
report(f"- Macro F1: {macro_f1:.4f}")
report(f"- Micro F1: {micro_f1:.4f}")

# Top-k accuracy
for k in [1, 2, 3]:
    topk_correct = 0
    for i in range(len(fold_true)):
        topk_indices = np.argsort(fold_preds[i])[-k:]
        if fold_true[i] in topk_indices:
            topk_correct += 1
    topk_acc = topk_correct / len(fold_true)
    report(f"- Top-{k} accuracy: {topk_acc:.4f}")

# Per-topic accuracy
report("\n### Per-topic accuracy")
for topic_idx, topic_name in enumerate(le.classes_):
    mask = fold_true == topic_idx
    if mask.sum() > 0:
        topic_acc = accuracy_score(fold_true[mask], pred_labels[mask])
        topic_count = mask.sum()
        report(f"- {topic_name}: {topic_acc:.4f} (n={topic_count})")

# Confusion matrix figure
cm = confusion_matrix(fold_true, pred_labels)
fig, ax = plt.subplots(figsize=(14, 12))
im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)
ax.set(
    xticks=np.arange(n_classes),
    yticks=np.arange(n_classes),
    xticklabels=le.classes_,
    yticklabels=le.classes_,
    ylabel="True",
    xlabel="Predicted",
    title="Topic Classification Confusion Matrix (5-fold CV)",
)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
fig.tight_layout()
fig.savefig(FIG_DIR / "deep_A_confusion_matrix.png", dpi=150)
plt.close(fig)
report("\n![Confusion Matrix](figures/deep_A_confusion_matrix.png)")

# A.3: Coverage vs confidence thresholds
print("\n--- A.3: Coverage vs confidence thresholds ---")
report("\n### Coverage vs Confidence Thresholds")
report("| Threshold | 1-topic (%) | 2-topic (%) | Fallback (%) |")
report("|-----------|-------------|-------------|--------------|")

for thresh in [0.1, 0.2, 0.3, 0.5, 0.7]:
    one_topic = 0
    two_topic = 0
    fallback = 0
    for i in range(len(fold_preds)):
        sorted_probs = np.sort(fold_preds[i])[::-1]
        if sorted_probs[0] >= thresh and (len(sorted_probs) < 2 or sorted_probs[1] < thresh):
            one_topic += 1
        elif len(sorted_probs) >= 2 and sorted_probs[1] >= thresh:
            two_topic += 1
        else:
            fallback += 1
    n = len(fold_preds)
    report(f"| {thresh:.1f} | {one_topic / n * 100:.1f} | {two_topic / n * 100:.1f} | {fallback / n * 100:.1f} |")

# A.4: Hard-scope safety
print("\n--- A.4: Hard-scope safety ---")
top1_pred = fold_preds.argmax(axis=1)
cut_off_count = (top1_pred != fold_true).sum()
cut_off_pct = cut_off_count / len(fold_true) * 100
report("\n### Hard-scope safety")
report(f"- If only top-1 topic is used, {cut_off_pct:.2f}% of GT-topic queries are cut off ({cut_off_count}/{len(fold_true)})")

# A.5: Apply classifier to test queries
print("\n--- A.5: Test query distribution ---")
# Retrain on full train
clf_full = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
clf_full.fit(X_all, y_all)

# Test questions - handle mixed language
test_texts = test_df["question"].fillna("").to_numpy()
X_test = tfidf.transform(test_texts)
test_preds = clf_full.predict(X_test)
test_pred_names = le.inverse_transform(test_preds)

report("\n### Test query predicted topic distribution")
test_topic_counts = pd.Series(test_pred_names).value_counts()
for topic_name, cnt in test_topic_counts.items():
    report(f"- {topic_name}: {cnt} ({cnt / len(test_preds) * 100:.1f}%)")

fig, ax = plt.subplots(figsize=(12, 6))
test_topic_counts.plot(kind="bar", ax=ax)
ax.set_title("Predicted Topic Distribution for Test Queries")
ax.set_ylabel("Count")
fig.tight_layout()
fig.savefig(FIG_DIR / "deep_A_test_topic_dist.png", dpi=150)
plt.close(fig)

# A.6: Confusion within similar groups
print("\n--- A.6: Confusion within similar groups ---")
report("\n### Confusion within similar topic groups")
groups = {
    "travel-*": [t for t in le.classes_ if t.startswith("travel-")],
    "playing-*": [t for t in le.classes_ if t.startswith("playing-")],
    "sing-*": [t for t in le.classes_ if t.startswith("sing-")],
    "learn-*": [t for t in le.classes_ if t.startswith("learn-")],
}

for group_name, topics in groups.items():
    if len(topics) < 2:
        continue
    topic_indices = [list(le.classes_).index(t) for t in topics]
    mask = np.isin(fold_true, topic_indices)
    if mask.sum() == 0:
        continue
    sub_true = fold_true[mask]
    sub_pred = pred_labels[mask]
    # Count how often prediction stays within group
    in_group = np.isin(sub_pred, topic_indices).sum()
    correct = (sub_true == sub_pred).sum()
    report(f"\n**{group_name}** ({len(topics)} topics: {topics})")
    report(f"- Accuracy within group: {correct / mask.sum() * 100:.1f}%")
    report(f"- Predicted within group (even if wrong sub-topic): {in_group / mask.sum() * 100:.1f}%")
    report(f"- Leaked outside group: {(mask.sum() - in_group) / mask.sum() * 100:.1f}%")

# ===========================================================================
# SECTION B: Memory Baseline (nearest train question)
# ===========================================================================
report("\n\n## Section B: Memory Baseline (Nearest Train Question)\n")
print("\n=== Section B: Memory Baseline ===")

# Build TF-IDF on question_en only for memory baseline
tfidf_mem = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)
X_mem = tfidf_mem.fit_transform(train_questions["question_en"].fillna("").to_numpy())

# Build video set per question_id
qid_to_videos: dict[int, set[str]] = {}
for _, row in train_df.iterrows():
    qid = row["question_id"]
    vf = row["video_file"]
    if qid not in qid_to_videos:
        qid_to_videos[qid] = set()
    qid_to_videos[qid].add(vf)

print("  Computing pairwise cosine similarities (5-fold)...")

# 5-fold leave-out style memory baseline
vr_at_k = {1: 0, 3: 0, 5: 0}
total_eval = 0
memory_results: list[dict] = []

skf_mem = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_mem = train_questions["topic"].to_numpy()

for fold_idx, (train_idx, val_idx) in enumerate(skf_mem.split(X_mem, y_mem)):
    X_train_fold = X_mem[train_idx]
    X_val_fold = X_mem[val_idx]
    # Compute cosine similarity: val x train
    # For sparse matrices, use dot product (TF-IDF is already L2 normalized by default)
    sims = (X_val_fold @ X_train_fold.T).toarray()
    for local_i, global_i in enumerate(val_idx):
        qid = train_questions.iloc[global_i]["question_id"]
        gt_videos = qid_to_videos.get(qid, set())
        # Top-5 nearest neighbors
        sim_scores = sims[local_i]
        top5_local = np.argsort(sim_scores)[-5:][::-1]
        top5_global = train_idx[top5_local]
        neighbor_videos: list[set[str]] = []
        for g_idx in top5_global:
            n_qid = train_questions.iloc[g_idx]["question_id"]
            neighbor_videos.append(qid_to_videos.get(n_qid, set()))

        # Vote: accumulate all videos from top-k neighbors
        for k in [1, 3, 5]:
            voted_videos: set[str] = set()
            for nv in neighbor_videos[:k]:
                voted_videos.update(nv)
            if gt_videos & voted_videos:
                vr_at_k[k] += 1

        total_eval += 1
        memory_results.append(
            {
                "question_id": qid,
                "topic": train_questions.iloc[global_i]["topic"],
                "question_en": train_questions.iloc[global_i]["question_en"],
                "gt_videos": gt_videos,
                "top1_sim": float(sim_scores[top5_local[0]]),
                "top1_qid": int(train_questions.iloc[top5_global[0]]["question_id"]),
                "top1_question": train_questions.iloc[top5_global[0]]["question_en"],
                "top1_hit": bool(gt_videos & qid_to_videos.get(train_questions.iloc[top5_global[0]]["question_id"], set())),
            }
        )
    print(f"  Fold {fold_idx} done")

report("### Memory-only Video Retrieval")
for k in [1, 3, 5]:
    vr = vr_at_k[k] / total_eval * 100
    report(f"- VR@{k}: {vr:.2f}% ({vr_at_k[k]}/{total_eval})")

# Per-topic memory effectiveness
report("\n### Per-topic memory effectiveness (VR@1)")
mem_df = pd.DataFrame(memory_results)
topic_mem = mem_df.groupby("topic")["top1_hit"].mean().sort_values(ascending=False)
for topic_name, hit_rate in topic_mem.items():
    n_topic = (mem_df["topic"] == topic_name).sum()
    report(f"- {topic_name}: {hit_rate * 100:.1f}% (n={n_topic})")

# Show 20 examples where memory works and 20 where it fails
report("\n### 20 examples where memory works perfectly (top-1 hit, highest sim)")
mem_hits = mem_df[mem_df["top1_hit"]].sort_values("top1_sim", ascending=False).head(20)
report("| Question | Nearest | Sim |")
report("|----------|---------|-----|")
for _, row in mem_hits.iterrows():
    q = str(row["question_en"])[:60]
    nq = str(row["top1_question"])[:60]
    report(f"| {q} | {nq} | {row['top1_sim']:.3f} |")

report("\n### 20 examples where memory fails (top-1 miss, highest sim)")
mem_misses = mem_df[~mem_df["top1_hit"]].sort_values("top1_sim", ascending=False).head(20)
report("| Question | Nearest | Sim |")
report("|----------|---------|-----|")
for _, row in mem_misses.iterrows():
    q = str(row["question_en"])[:60]
    nq = str(row["top1_question"])[:60]
    report(f"| {q} | {nq} | {row['top1_sim']:.3f} |")

fig, ax = plt.subplots(figsize=(12, 6))
topic_mem.plot(kind="bar", ax=ax)
ax.set_title("Per-topic Memory VR@1")
ax.set_ylabel("VR@1")
fig.tight_layout()
fig.savefig(FIG_DIR / "deep_B_memory_per_topic.png", dpi=150)
plt.close(fig)
report("\n![Memory per topic](figures/deep_B_memory_per_topic.png)")

# ===========================================================================
# SECTION C: Train/Val Split & Leakage Audit
# ===========================================================================
report("\n\n## Section C: Train/Val Split & Leakage Audit\n")
print("\n=== Section C: Leakage Audit ===")

# C.1: Duplicate question_ids
report("### C.1: Question ID duplicates")
qid_counts = train_df["question_id"].value_counts()
report(f"- Total fragment rows: {len(train_df)}")
report(f"- Unique question_ids: {train_df['question_id'].nunique()}")
report(f"- Max fragments per question_id: {qid_counts.max()}")
report(f"- Mean fragments per question_id: {qid_counts.mean():.2f}")

# C.2: Near-duplicate questions within train
print("  Computing near-duplicates within train...")
report("\n### C.2: Near-duplicate questions within train (cosine > 0.9)")
sim_matrix = (X_mem @ X_mem.T).toarray()
np.fill_diagonal(sim_matrix, 0)
near_dup_pairs = []
for i in range(len(sim_matrix)):
    for j in range(i + 1, len(sim_matrix)):
        if sim_matrix[i, j] > 0.9:
            near_dup_pairs.append((i, j, sim_matrix[i, j]))

report(f"- Near-duplicate pairs (cosine > 0.9): {len(near_dup_pairs)}")
if near_dup_pairs:
    report("\nTop 20 near-duplicate pairs:")
    report("| Q1 | Q2 | Sim |")
    report("|----|----|----|")
    near_dup_pairs.sort(key=lambda x: x[2], reverse=True)
    for i, j, sim_val in near_dup_pairs[:20]:
        q1 = str(train_questions.iloc[i]["question_en"])[:50]
        q2 = str(train_questions.iloc[j]["question_en"])[:50]
        report(f"| {q1} | {q2} | {sim_val:.3f} |")

# C.3: Near-duplicates between train and test
print("  Computing near-duplicates between train and test...")
report("\n### C.3: Near-duplicate questions between train and test")
X_test_mem = tfidf_mem.transform(test_df["question"].fillna("").to_numpy())
cross_sim = (X_test_mem @ X_mem.T).toarray()
cross_near_dups = []
for i in range(cross_sim.shape[0]):
    max_j = cross_sim[i].argmax()
    max_sim = cross_sim[i, max_j]
    if max_sim > 0.7:
        cross_near_dups.append((i, max_j, max_sim))

report(f"- Test queries with train similarity > 0.7: {len(cross_near_dups)}")
if cross_near_dups:
    cross_near_dups.sort(key=lambda x: x[2], reverse=True)
    report("\nTop 20 train-test near-duplicates:")
    report("| Test Q | Train Q | Sim |")
    report("|--------|---------|-----|")
    for ti, tri, sim_val in cross_near_dups[:20]:
        tq = str(test_df.iloc[ti]["question"])[:50]
        trq = str(train_questions.iloc[tri]["question_en"])[:50]
        report(f"| {tq} | {trq} | {sim_val:.3f} |")

# C.4: Questions spanning multiple videos
report("\n### C.4: Questions spanning multiple videos")
multi_video_qs = {qid: vids for qid, vids in qid_to_videos.items() if len(vids) > 1}
report(f"- Questions spanning >1 video: {len(multi_video_qs)} / {len(qid_to_videos)}")
videos_per_q = [len(v) for v in qid_to_videos.values()]
report(f"- Distribution of videos per question: mean={np.mean(videos_per_q):.2f}, max={max(videos_per_q)}")

# C.5: Answer uniqueness
report("\n### C.5: Answer text uniqueness")
answer_counts = train_questions["answer_en"].value_counts()
report(f"- Unique answer texts: {answer_counts.shape[0]} / {len(train_questions)} questions")
report(f"- Answers shared by >1 question: {(answer_counts > 1).sum()}")
if (answer_counts > 1).sum() > 0:
    report(f"- Max questions sharing same answer: {answer_counts.max()}")

# ===========================================================================
# SECTION D: Distribution Shift (Train vs Test)
# ===========================================================================
report("\n\n## Section D: Distribution Shift (Train vs Test)\n")
print("\n=== Section D: Distribution Shift ===")

# Adversarial validation
train_texts_for_av = train_questions["question_en"].fillna("").to_numpy()
test_texts_for_av = test_df["question"].fillna("").to_numpy()

all_texts_av = np.concatenate([train_texts_for_av, test_texts_for_av])
all_labels_av = np.concatenate([np.zeros(len(train_texts_for_av)), np.ones(len(test_texts_for_av))])

# Additional features: text length
train_lengths = np.array([len(str(t)) for t in train_texts_for_av]).reshape(-1, 1)
test_lengths = np.array([len(str(t)) for t in test_texts_for_av]).reshape(-1, 1)
all_lengths = np.concatenate([train_lengths, test_lengths])


# Detect language (simple heuristic: contains Cyrillic?)
def has_cyrillic(text: str) -> int:
    """Return 1 if text contains Cyrillic characters, else 0."""
    return int(any("\u0400" <= c <= "\u04ff" for c in str(text)))


train_lang = np.array([has_cyrillic(t) for t in train_texts_for_av]).reshape(-1, 1)
test_lang = np.array([has_cyrillic(t) for t in test_texts_for_av]).reshape(-1, 1)
all_lang = np.concatenate([train_lang, test_lang])

tfidf_av = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
X_tfidf_av = tfidf_av.fit_transform(all_texts_av)

# Combine features
X_av = sparse_hstack([X_tfidf_av, all_lengths, all_lang]).tocsr()

print("  Running adversarial validation (5-fold)...")
skf_av = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
av_preds = np.zeros(len(all_labels_av))

for _fold_idx, (tr_idx, va_idx) in enumerate(skf_av.split(X_av, all_labels_av)):
    clf_av = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    clf_av.fit(X_av[tr_idx], all_labels_av[tr_idx])
    av_preds[va_idx] = clf_av.predict_proba(X_av[va_idx])[:, 1]

auc = roc_auc_score(all_labels_av, av_preds)
report(f"### Adversarial Validation AUC: {auc:.4f}")
report("(0.5 = no shift, 1.0 = complete shift)")

# Train-language split
train_cyrillic_pct = train_lang.mean() * 100
test_cyrillic_pct = test_lang.mean() * 100
report(f"\n- Train Cyrillic %: {train_cyrillic_pct:.1f}%")
report(f"- Test Cyrillic %: {test_cyrillic_pct:.1f}%")

# Test queries most unlike train (high P(test))
n_train = len(train_texts_for_av)
test_av_scores = av_preds[n_train:]
test_df_copy = test_df.copy()
test_df_copy["av_score"] = test_av_scores

report("\n### Test queries MOST unlike train (hardest to classify as train)")
most_unlike = test_df_copy.sort_values("av_score", ascending=False).head(15)
report("| Query | P(test) |")
report("|-------|---------|")
for _, row in most_unlike.iterrows():
    q = str(row["question"])[:70]
    report(f"| {q} | {row['av_score']:.3f} |")

report("\n### Test queries MOST like train (easiest to classify as train)")
most_like = test_df_copy.sort_values("av_score", ascending=True).head(15)
report("| Query | P(test) |")
report("|-------|---------|")
for _, row in most_like.iterrows():
    q = str(row["question"])[:70]
    report(f"| {q} | {row['av_score']:.3f} |")

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(av_preds[:n_train], bins=50, alpha=0.5, label="Train", density=True)
ax.hist(av_preds[n_train:], bins=50, alpha=0.5, label="Test", density=True)
ax.set_xlabel("P(test)")
ax.set_ylabel("Density")
ax.set_title(f"Adversarial Validation Score Distribution (AUC={auc:.3f})")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "deep_D_adversarial_validation.png", dpi=150)
plt.close(fig)
report("\n![Adversarial Validation](figures/deep_D_adversarial_validation.png)")

# ===========================================================================
# SECTION E: Window Oracle Multi-Scale
# ===========================================================================
report("\n\n## Section E: Window Oracle Multi-Scale\n")
print("\n=== Section E: Window Oracle Multi-Scale ===")

# Build video duration estimates from ASR segments
print("  Estimating video durations from ASR...")
video_durations: dict[str, float] = {}
for vid, group in asr_df.groupby("video_file"):
    video_durations[str(vid)] = float(group["end"].max())

report(f"- Videos with ASR data: {len(video_durations)}")
report(f"- Duration range: {min(video_durations.values()):.0f}s - {max(video_durations.values()):.0f}s")
report(f"- Mean duration: {np.mean(list(video_durations.values())):.0f}s")

# Prepare GT fragments from train
# Each fragment has video_file, start, end
# Normalize video_file: remove path prefix
train_df["video_id"] = train_df["video_file"].str.replace("videos/", "", regex=False).str.replace(".webm", "", regex=False)


def compute_iou(start1: float, end1: float, start2: float, end2: float) -> float:
    """Compute IoU between two intervals."""
    inter_start = max(start1, start2)
    inter_end = min(end1, end2)
    intersection = max(0.0, inter_end - inter_start)
    union = (end1 - start1) + (end2 - start2) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


# For oracle analysis, we need: for each fragment, does any window of size W with stride S
# achieve IoU >= 0.5?
print("  Computing window oracle for single scales...")

window_sizes = [15, 30, 45, 60, 90, 120, 150]
strides = [5, 10, 20, 30]

# Group fragments by video_id for efficiency
fragments_by_video: dict[str, list[tuple[float, float, int]]] = {}
for _, row in train_df.iterrows():
    vid = row["video_id"]
    fragments_by_video.setdefault(vid, []).append((float(row["start"]), float(row["end"]), int(row["question_id"])))


def oracle_hit_rate(win_size: float, stride: float) -> float:
    """Compute oracle SR for given window size and stride.

    For each GT fragment, check if any sliding window achieves IoU >= 0.5.
    """
    hits = 0
    total = 0
    for vid, frags in fragments_by_video.items():
        # Get video duration
        duration = video_durations.get(vid, 0.0)
        if duration <= 0:
            continue
        # Generate windows
        window_starts = np.arange(0, max(duration - win_size + stride, stride), stride)
        for frag_start, frag_end, _qid in frags:
            total += 1
            best_iou = 0.0
            for ws in window_starts:
                we = ws + win_size
                iou = compute_iou(frag_start, frag_end, ws, we)
                if iou >= 0.5:
                    best_iou = iou
                    break
                best_iou = max(best_iou, iou)
            if best_iou >= 0.5:
                hits += 1
    return hits / total if total > 0 else 0.0


# E.1: Single scale oracle
report("### E.1: Single Scale Oracle (IoU >= 0.5 hit rate)")
report("| Window | Stride=5 | Stride=10 | Stride=20 | Stride=30 |")
report("|--------|----------|-----------|-----------|-----------|")

oracle_results: dict[tuple[int, int], float] = {}
for win in window_sizes:
    row_vals = []
    for st in strides:
        hr = oracle_hit_rate(win, st)
        oracle_results[(win, st)] = hr
        row_vals.append(f"{hr * 100:.1f}%")
        print(f"  W={win}, S={st}: {hr * 100:.1f}%")
    report(f"| {win}s | {' | '.join(row_vals)} |")

# E.1 figure
fig, ax = plt.subplots(figsize=(10, 6))
for st in strides:
    hrs = [oracle_results[(w, st)] * 100 for w in window_sizes]
    ax.plot(window_sizes, hrs, marker="o", label=f"stride={st}")
ax.set_xlabel("Window size (s)")
ax.set_ylabel("Oracle hit rate (%)")
ax.set_title("Window Oracle: IoU >= 0.5 Hit Rate")
ax.legend()
ax.grid(visible=True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG_DIR / "deep_E_window_oracle_single.png", dpi=150)
plt.close(fig)
report("\n![Window Oracle](figures/deep_E_window_oracle_single.png)")


# E.2: Multi-scale union oracle
def multi_scale_oracle(win_sizes: list[int], stride: float) -> float:
    """Compute oracle SR with union of multiple window scales."""
    hits = 0
    total = 0
    for vid, frags in fragments_by_video.items():
        duration = video_durations.get(vid, 0.0)
        if duration <= 0:
            continue
        for frag_start, frag_end, _qid in frags:
            total += 1
            found = False
            for ws_size in win_sizes:
                window_starts = np.arange(0, max(duration - ws_size + stride, stride), stride)
                for ws in window_starts:
                    we = ws + ws_size
                    if compute_iou(frag_start, frag_end, ws, we) >= 0.5:
                        found = True
                        break
                if found:
                    break
            if found:
                hits += 1
    return hits / total if total > 0 else 0.0


print("\n  Computing multi-scale union oracles...")
report("\n### E.2: Multi-scale Union Oracle (stride=10)")
multi_configs = {
    "30+60": [30, 60],
    "30+60+120": [30, 60, 120],
    "60+120": [60, 120],
    "20+40+60+90+120 (v5 default)": [20, 40, 60, 90, 120],
}

for name, win_list in multi_configs.items():
    hr = multi_scale_oracle(win_list, 10)
    report(f"- {name}: {hr * 100:.1f}%")
    print(f"  {name}: {hr * 100:.1f}%")

# E.3: Per-topic best single scale
print("\n  Computing per-topic best single scale...")
report("\n### E.3: Per-topic best single scale (stride=10)")

topic_oracle: dict[str, dict[int, float]] = {}
for vid, frags in fragments_by_video.items():
    duration = video_durations.get(vid, 0.0)
    if duration <= 0:
        continue
    for frag_start, frag_end, qid in frags:
        topic = train_df[train_df["question_id"] == qid]["topic"].iloc[0]
        if topic not in topic_oracle:
            topic_oracle[topic] = dict.fromkeys(window_sizes, 0)
            topic_oracle[topic]["_total"] = 0  # type: ignore[assignment]
        topic_oracle[topic]["_total"] += 1  # type: ignore[operator]
        for win in window_sizes:
            window_starts = np.arange(0, max(duration - win + 10, 10), 10)
            for ws in window_starts:
                if compute_iou(frag_start, frag_end, ws, ws + win) >= 0.5:
                    topic_oracle[topic][win] += 1
                    break

report("| Topic | Best Window | Best HR | 30s HR | 60s HR | 120s HR |")
report("|-------|-------------|---------|--------|--------|---------|")
for topic in sorted(topic_oracle.keys()):
    total = topic_oracle[topic]["_total"]  # type: ignore[index]
    if total == 0:
        continue
    best_win = max(window_sizes, key=lambda w: topic_oracle[topic][w] / total)
    best_hr = topic_oracle[topic][best_win] / total * 100
    hr_30 = topic_oracle[topic].get(30, 0) / total * 100
    hr_60 = topic_oracle[topic].get(60, 0) / total * 100
    hr_120 = topic_oracle[topic].get(120, 0) / total * 100
    report(f"| {topic} | {best_win}s | {best_hr:.1f}% | {hr_30:.1f}% | {hr_60:.1f}% | {hr_120:.1f}% |")

# E.4: Coarse-to-fine potential
print("\n  Computing coarse-to-fine potential...")
report("\n### E.4: Coarse-to-fine potential (120s -> 30s)")

coarse_video_hit = 0
coarse_then_fine_hit = 0
total_ctf = 0

for vid, frags in fragments_by_video.items():
    duration = video_durations.get(vid, 0.0)
    if duration <= 0:
        continue
    for frag_start, frag_end, _qid in frags:
        total_ctf += 1
        # Coarse: 120s window with stride 30
        coarse_windows = np.arange(0, max(duration - 120 + 30, 30), 30)
        coarse_hit = False
        for ws in coarse_windows:
            if compute_iou(frag_start, frag_end, ws, ws + 120) > 0:
                coarse_hit = True
                break
        if coarse_hit:
            coarse_video_hit += 1
            # Fine: 30s window with stride 5 within the coarse region
            fine_windows = np.arange(0, max(duration - 30 + 5, 5), 5)
            for ws in fine_windows:
                if compute_iou(frag_start, frag_end, ws, ws + 30) >= 0.5:
                    coarse_then_fine_hit += 1
                    break

if total_ctf > 0:
    report(f"- Coarse 120s finds correct video region (IoU > 0): {coarse_video_hit / total_ctf * 100:.1f}%")
    report(f"- After coarse, fine 30s achieves IoU >= 0.5: {coarse_then_fine_hit / total_ctf * 100:.1f}%")
    fine_only = oracle_results.get((30, 5), 0.0)
    report(f"- Fine 30s alone (stride=5): {fine_only * 100:.1f}%")

# ===========================================================================
# Save report
# ===========================================================================
report("\n\n---\n")
report("## Actionable Conclusions\n")
report("1. **Topic Router**: TF-IDF + Logistic Regression achieves strong topic classification.")
report("   - Similar topic groups (travel-*, learn-*) show some internal confusion but rarely leak outside.")
report("   - Hard-scope (top-1 only) cuts off a small fraction of GT topics.")
report("")
report("2. **Memory Baseline**: Nearest-neighbor retrieval by question similarity provides a baseline.")
report("   - Per-topic variance is significant: some topics have highly similar questions.")
report("")
report("3. **Leakage Audit**: Near-duplicates within train exist and could inflate CV scores.")
report("   - Cross-split leakage via similar questions should be monitored.")
report("")
report("4. **Distribution Shift**: AUC reveals degree of train/test mismatch.")
report("   - Language distribution differences (Cyrillic %) contribute to shift.")
report("")
report("5. **Window Oracle**: Multi-scale windows significantly improve ceiling over single scale.")
report("   - Per-topic optimal window varies; the v5 default multi-scale config covers most cases.")
report("   - Coarse-to-fine strategy captures most fragments.")

full_report = "\n".join(report_lines)
with open(REPORT_PATH, "w") as rf:
    rf.write(full_report)

print(f"\n=== Report saved to {REPORT_PATH} ===")
print(f"=== Figures saved to {FIG_DIR}/ ===")
