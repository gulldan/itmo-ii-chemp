"""Main orchestrator for the modular V5 baseline."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
from loguru import logger
from qdrant_client import QdrantClient
from tqdm.auto import tqdm

from v5.auxiliary_retrieval import (
    MemoryArtifacts,
    OcrArtifacts,
    build_memory_artifacts,
    build_ocr_artifacts,
    discover_memory_ground_truth_path,
    discover_ocr_results_path,
    prepare_memory_artifacts_runtime,
    prepare_ocr_artifacts_runtime,
)
from v5.config import Config, resolve_visual_frame_cache_dir
from v5.contracts import FragmentRecord, SceneRecord, SearchHit, canonical_video_file, load_corpus, load_ground_truth
from v5.fragment_builder import FragmentBuilder
from v5.index_store import build_index
from v5.keyframes import extract_fragment_keyframes
from v5.learned_fusion import LearnedFusionArtifacts, fit_learned_fusion
from v5.persistence import load_index, save_index
from v5.reranker import QwenReranker
from v5.search_runtime import SearchArtifacts, SearchService
from v5.sparse import SparseBM25, char_trigram_tokenizer, word_tokenizer
from v5.text_encoder import TextEncoder
from v5.topic_router import TopicRouterArtifacts, build_topic_router_artifacts
from v5.transcript_source import TranscriptProvider


class Pipeline:
    """Coordinate preprocessing, indexing, persistence, and query-time services."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self.scenes: list[SceneRecord] = []
        self.fragments: list[FragmentRecord] = []
        self.scene_text_vectors: np.ndarray = np.array([], dtype=np.float32)
        self.fragment_text_vectors: np.ndarray = np.array([], dtype=np.float32)
        self.fragment_visual_vectors: np.ndarray = np.array([], dtype=np.float32)
        self.scene_word_bm25: SparseBM25 | None = None
        self.scene_char_bm25: SparseBM25 | None = None
        self.word_bm25: SparseBM25 | None = None
        self.char_bm25: SparseBM25 | None = None
        self.qdrant: QdrantClient | None = None
        self.text_encoder: TextEncoder | None = None
        self.reranker: QwenReranker | None = None
        self.memory_artifacts: MemoryArtifacts | None = None
        self.topic_router_artifacts: TopicRouterArtifacts | None = None
        self.ocr_artifacts: OcrArtifacts | None = None
        self.learned_fusion_artifacts: LearnedFusionArtifacts | None = None
        self._scene_index_by_id: dict[str, int] = {}
        self._fragment_index_by_id: dict[str, int] = {}
        self._fragment_indexes_by_scene_id: dict[str, list[int]] = {}
        self._fragment_indexes_by_video_id: dict[str, list[int]] = {}

        self.transcript_provider = TranscriptProvider(self.cfg)
        self.fragment_builder = FragmentBuilder(self.cfg)
        self.search_service: SearchService | None = None

    @classmethod
    def from_index(cls, path: str, cfg: Config | None = None) -> Pipeline:
        """Restore a V5 pipeline from a saved index.

        Args:
            path: Path to the serialized V5 index.
            cfg: Optional runtime config override.

        Returns:
            Restored pipeline ready for query-time search.
        """
        restore_t0 = time.perf_counter()
        logger.info("restoring pipeline from index: {}", path)
        pipe = cls(cfg)

        t0 = time.perf_counter()
        (
            pipe.scenes,
            pipe.fragments,
            pipe.scene_text_vectors,
            pipe.fragment_text_vectors,
            pipe.fragment_visual_vectors,
            pipe.word_bm25,
            pipe.char_bm25,
            pipe.memory_artifacts,
            pipe.topic_router_artifacts,
            pipe.ocr_artifacts,
            pipe.learned_fusion_artifacts,
        ) = load_index(path)
        pipe._rebuild_state()
        pipe._ensure_sparse_indices()
        pipe._ensure_auxiliary_artifacts_runtime()
        logger.info("rebuild_state: {:.4f}s ({} fragments)", time.perf_counter() - t0, len(pipe.fragments))

        if pipe.cfg.retrieval_backend == "qdrant_hybrid":
            t0 = time.perf_counter()
            pipe._build_qdrant(force_rebuild=False)
            logger.info("qdrant restore: {:.2f}s", time.perf_counter() - t0)
        else:
            logger.info("qdrant restore skipped: backend={}", pipe.cfg.retrieval_backend)

        pipe._refresh_search_service()
        logger.info("PIPELINE RESTORE TOTAL: {:.2f}s", time.perf_counter() - restore_t0)
        return pipe

    def _rebuild_state(self) -> None:
        """Rebuild fast lookup structures derived from fragment records."""
        self._scene_index_by_id = {scene.scene_id: index for index, scene in enumerate(self.scenes)}
        self._fragment_index_by_id = {fragment.fragment_id: index for index, fragment in enumerate(self.fragments)}
        grouped: dict[str, list[int]] = {}
        grouped_by_video: dict[str, list[int]] = {}
        for index, fragment in enumerate(self.fragments):
            grouped.setdefault(fragment.scene_id, []).append(index)
            grouped_by_video.setdefault(canonical_video_file(fragment.video_file), []).append(index)
        self._fragment_indexes_by_scene_id = grouped
        self._fragment_indexes_by_video_id = grouped_by_video

    def _qdrant_client(self) -> QdrantClient:
        """Create the local Qdrant client configured for this pipeline."""
        if self.cfg.qdrant_in_memory:
            return QdrantClient(":memory:")
        os.makedirs(self.cfg.qdrant_path, exist_ok=True)
        return QdrantClient(path=self.cfg.qdrant_path)

    def _index_fingerprint(self) -> str:
        """Hash indexed fragment content to detect stale persisted collections."""
        digest = hashlib.sha256()
        for fragment in self.fragments:
            digest.update(fragment.fragment_id.encode("utf-8"))
            digest.update(b"\0")
            digest.update(fragment.video_file.encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(fragment.start_ms).encode("ascii"))
            digest.update(b"\0")
            digest.update(str(fragment.end_ms).encode("ascii"))
            digest.update(b"\0")
            digest.update(fragment.fragment_text.encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    def _fingerprint_path(self) -> Path | None:
        """Return the fingerprint file path for disk-backed Qdrant collections."""
        if self.cfg.qdrant_in_memory:
            return None
        return Path(self.cfg.qdrant_path) / f"{self.cfg.collection_name}.sha256"

    def _build_qdrant(self, *, force_rebuild: bool) -> None:
        """Materialize or reuse the local Qdrant collection.

        Args:
            force_rebuild: Whether to rebuild even when the on-disk collection
                fingerprint matches the current fragment set.
        """
        if self.word_bm25 is None or self.char_bm25 is None:
            msg = "Sparse indices are not initialized."
            raise RuntimeError(msg)
        if self.fragment_text_vectors.size == 0:
            msg = "Fragment vectors are not initialized."
            raise RuntimeError(msg)

        client = self._qdrant_client()
        fingerprint = self._index_fingerprint()
        fingerprint_path = self._fingerprint_path()
        if not force_rebuild and client.collection_exists(self.cfg.collection_name):
            collection = client.get_collection(self.cfg.collection_name)
            if (
                int(collection.points_count or 0) == len(self.fragments)
                and fingerprint_path is not None
                and fingerprint_path.exists()
                and fingerprint_path.read_text(encoding="utf-8").strip() == fingerprint
            ):
                self.qdrant = client
                return

        build_index(
            client,
            self.cfg,
            self.cfg.collection_name,
            self.fragments,
            self.fragment_text_vectors,
            self.word_bm25,
            self.char_bm25,
            self.fragment_text_vectors.shape[1],
        )
        if fingerprint_path is not None:
            fingerprint_path.write_text(fingerprint, encoding="utf-8")
        self.qdrant = client

    def _refresh_search_service(self) -> None:
        """Recreate the query-time service from the current in-memory artifacts."""
        if (
            self.word_bm25 is None
            or self.char_bm25 is None
            or self.scene_word_bm25 is None
            or self.scene_char_bm25 is None
            or not self.fragments
        ):
            self.search_service = None
            return
        scene_only_dense = (
            self.cfg.retrieval_backend == "dense_flat"
            and self.cfg.dense_search_strategy == "scene_then_fragment"
            and bool(self.scenes)
        )
        if not scene_only_dense and self.fragment_text_vectors.size == 0:
            self.search_service = None
            return
        self.search_service = SearchService(
            self.cfg,
            SearchArtifacts(
                qdrant=self.qdrant,
                word_bm25=self.word_bm25,
                char_bm25=self.char_bm25,
                scene_word_bm25=self.scene_word_bm25,
                scene_char_bm25=self.scene_char_bm25,
                scenes=self.scenes,
                fragments=self.fragments,
                scene_text_vectors=self.scene_text_vectors,
                fragment_text_vectors=self.fragment_text_vectors,
                fragment_visual_vectors=self.fragment_visual_vectors,
                memory_artifacts=self.memory_artifacts,
                topic_router_artifacts=self.topic_router_artifacts,
                ocr_artifacts=self.ocr_artifacts,
                learned_fusion_artifacts=self.learned_fusion_artifacts,
                scene_index_by_id=self._scene_index_by_id,
                fragment_index_by_id=self._fragment_index_by_id,
                fragment_indexes_by_scene_id=self._fragment_indexes_by_scene_id,
                fragment_indexes_by_video_id=self._fragment_indexes_by_video_id,
            ),
        )

    def _ensure_text_encoder(self) -> None:
        """Create the shared text encoder lazily when search or indexing needs it."""
        if self.text_encoder is None:
            self.text_encoder = TextEncoder(
                self.cfg.text_model_name,
                backend=self.cfg.text_encoder_backend,
                local_files_only=self.cfg.text_model_local_files_only,
                trust_remote_code=self.cfg.text_model_trust_remote_code,
                query_prompt_name=self.cfg.text_query_prompt_name,
                encode_batch_size=self.cfg.text_batch_size,
                max_seq_length=self.cfg.text_max_seq_length,
                text_device=self.cfg.text_device,
                vllm_gpu_memory_utilization=self.cfg.vllm_gpu_memory_utilization,
                vllm_tensor_parallel_size=self.cfg.vllm_tensor_parallel_size,
                vllm_cpu_offload_gb=self.cfg.vllm_cpu_offload_gb,
                vllm_kv_cache_memory_bytes=self.cfg.vllm_kv_cache_memory_bytes,
                show_progress=self.cfg.show_progress,
            )

    def _ensure_reranker(self, *, force: bool = False) -> None:
        """Create the optional cross-encoder reranker lazily for query-time use."""
        if self.reranker is not None or (not force and not self.cfg.cross_encoder_rerank_enabled):
            return
        self.reranker = QwenReranker(
            self.cfg.cross_encoder_rerank_model_name,
            local_files_only=self.cfg.text_model_local_files_only,
            trust_remote_code=self.cfg.text_model_trust_remote_code,
            batch_size=self.cfg.cross_encoder_rerank_batch_size,
            max_length=self.cfg.cross_encoder_rerank_max_length,
            instruction=self.cfg.cross_encoder_rerank_instruction,
            text_device=self.cfg.text_device,
        )

    def warm_text_encoder(self) -> None:
        """Preload the query-time text encoder."""
        self._ensure_text_encoder()
        self._ensure_reranker()
        self._ensure_scene_vectors()
        self._ensure_auxiliary_artifacts()

    def _should_encode_scene_vectors(self) -> bool:
        """Return ``True`` when dense scene embeddings are required by the runtime."""
        return self.cfg.dense_search_strategy == "scene_then_fragment"

    def _ensure_scene_vectors(self) -> None:
        """Encode scene-level vectors lazily for restored legacy indices."""
        if not self._should_encode_scene_vectors() or not self.scenes or self.scene_text_vectors.size != 0:
            return
        self._ensure_text_encoder()
        if self.text_encoder is None:
            msg = "Failed to initialize text encoder for scene embeddings."
            raise RuntimeError(msg)
        scene_texts = [scene.scene_text or "[no dialogue]" for scene in self.scenes]
        t0 = time.perf_counter()
        self.scene_text_vectors = self.text_encoder.encode_documents(scene_texts)
        logger.info("scene encoding: {} scenes in {:.2f}s", len(scene_texts), time.perf_counter() - t0)
        self._refresh_search_service()

    def _ensure_sparse_indices(self) -> None:
        """Prepare transient sparse retrieval state for scenes and fragments."""
        fragment_texts = [fragment.fragment_text or "[no dialogue]" for fragment in self.fragments]
        if self.word_bm25 is not None:
            self.word_bm25.prepare_runtime(fragment_texts)
        if self.char_bm25 is not None:
            self.char_bm25.prepare_runtime(fragment_texts)

        scene_texts = [scene.scene_text or "[no dialogue]" for scene in self.scenes]
        if self.scene_word_bm25 is None:
            self.scene_word_bm25 = SparseBM25(word_tokenizer)
            self.scene_word_bm25.fit(scene_texts)
        else:
            self.scene_word_bm25.prepare_runtime(scene_texts)

        if self.scene_char_bm25 is None:
            self.scene_char_bm25 = SparseBM25(char_trigram_tokenizer)
            self.scene_char_bm25.fit(scene_texts)
        else:
            self.scene_char_bm25.prepare_runtime(scene_texts)

    def _ensure_auxiliary_artifacts_runtime(self) -> None:
        """Restore transient BM25 runtime state for optional auxiliary branches."""
        if self.memory_artifacts is not None:
            prepare_memory_artifacts_runtime(self.memory_artifacts)
        if self.ocr_artifacts is not None:
            prepare_ocr_artifacts_runtime(self.ocr_artifacts)

    def _ensure_auxiliary_artifacts(self) -> None:
        """Build optional memory/OCR branches lazily when enabled by config."""
        rebuilt = False
        shared_ground_truth_path = discover_memory_ground_truth_path(self.cfg.corpus_root, self.cfg.memory_ground_truth_path)
        learned_fusion_ground_truth_path = discover_memory_ground_truth_path(
            self.cfg.corpus_root,
            self.cfg.learned_fusion_ground_truth_path or self.cfg.memory_ground_truth_path,
        )
        if self.cfg.memory_retriever_enabled and self.memory_artifacts is None:
            memory_path = shared_ground_truth_path
            if self.cfg.memory_ground_truth_path and memory_path is None:
                msg = f"Memory ground truth file does not exist: {self.cfg.memory_ground_truth_path}"
                raise FileNotFoundError(msg)
            if memory_path is not None:
                self._ensure_text_encoder()
                if self.text_encoder is None:
                    msg = "Failed to initialize text encoder for memory retriever."
                    raise RuntimeError(msg)
                t0 = time.perf_counter()
                self.memory_artifacts = build_memory_artifacts(
                    memory_path,
                    self.text_encoder,
                    show_progress=self.cfg.show_progress,
                )
                logger.info("memory branch build: {:.2f}s", time.perf_counter() - t0)
                rebuilt = self.memory_artifacts is not None or rebuilt
            else:
                logger.warning("memory retriever enabled but no train QA file was found; branch is skipped")

        if self.cfg.topic_prior_enabled and self.topic_router_artifacts is None:
            if self.cfg.memory_ground_truth_path and shared_ground_truth_path is None:
                msg = f"Topic-router train file does not exist: {self.cfg.memory_ground_truth_path}"
                raise FileNotFoundError(msg)
            if shared_ground_truth_path is not None:
                t0 = time.perf_counter()
                self.topic_router_artifacts = build_topic_router_artifacts(shared_ground_truth_path)
                logger.info("topic router build: {:.2f}s", time.perf_counter() - t0)
                rebuilt = self.topic_router_artifacts is not None or rebuilt
            else:
                logger.warning("topic prior enabled but no train QA file was found; topic router is skipped")

        if self.cfg.ocr_lexical_enabled and self.ocr_artifacts is None:
            ocr_path = discover_ocr_results_path(self.cfg.corpus_root, self.cfg.ocr_results_path)
            if self.cfg.ocr_results_path and ocr_path is None:
                msg = f"OCR results file does not exist: {self.cfg.ocr_results_path}"
                raise FileNotFoundError(msg)
            if ocr_path is not None:
                t0 = time.perf_counter()
                self.ocr_artifacts = build_ocr_artifacts(
                    ocr_path,
                    self.fragments,
                    show_progress=self.cfg.show_progress,
                )
                logger.info("ocr lexical branch build: {:.2f}s", time.perf_counter() - t0)
                rebuilt = self.ocr_artifacts is not None or rebuilt
            else:
                logger.warning("ocr lexical branch enabled but no OCR results parquet was found; branch is skipped")

        if self.cfg.learned_fusion_enabled and self.learned_fusion_artifacts is None:
            if self.cfg.learned_fusion_ground_truth_path and learned_fusion_ground_truth_path is None:
                msg = f"Learned fusion train file does not exist: {self.cfg.learned_fusion_ground_truth_path}"
                raise FileNotFoundError(msg)
            if learned_fusion_ground_truth_path is not None:
                self._ensure_text_encoder()
                if self.text_encoder is None:
                    msg = "Failed to initialize text encoder for learned fusion."
                    raise RuntimeError(msg)
                if self.cfg.cross_encoder_rerank_enabled:
                    self._ensure_reranker()
                if self.search_service is None:
                    self._refresh_search_service()
                if self.search_service is None:
                    msg = "Search service is not initialized for learned fusion training."
                    raise RuntimeError(msg)

                t0 = time.perf_counter()
                judgements = load_ground_truth(learned_fusion_ground_truth_path)
                feature_rows: list[dict[str, float]] = []
                labels: list[int] = []
                sample_weights: list[float] = []
                iterator = tqdm(
                    judgements,
                    desc="train learned fusion",
                    unit="query",
                    disable=not self.cfg.show_progress,
                )
                training_limit = max(self.cfg.learned_fusion_training_limit, self.cfg.candidate_limit)
                for judgement in iterator:
                    hits = self.search_service.search(
                        judgement.query,
                        self.text_encoder,
                        top_k=training_limit,
                        use_secondary_rerank=self.cfg.secondary_rerank_enabled,
                        reranker=self.reranker,
                        use_cross_encoder_rerank=self.cfg.cross_encoder_rerank_enabled,
                        use_learned_fusion=False,
                    )
                    rows, row_labels, row_weights = self.search_service.build_learned_fusion_training_rows(
                        judgement.query,
                        hits,
                        [
                            (fragment.video_file, fragment.start_ms, fragment.end_ms)
                            for fragment in judgement.relevant_fragments
                        ],
                    )
                    feature_rows.extend(rows)
                    labels.extend(row_labels)
                    sample_weights.extend(row_weights)
                self.learned_fusion_artifacts = fit_learned_fusion(
                    feature_rows,
                    labels,
                    sample_weights=sample_weights,
                )
                logger.info("learned fusion build: {:.2f}s", time.perf_counter() - t0)
                rebuilt = self.learned_fusion_artifacts is not None or rebuilt
            else:
                logger.warning("learned fusion enabled but no train QA file was found; branch is skipped")

        if rebuilt:
            self._refresh_search_service()

    def run(self) -> None:
        """Index the full corpus described by the config.

        Raises:
            ValueError: If the corpus source is missing or yields no fragments.
            RuntimeError: If required indexing components cannot be initialized.
        """
        pipeline_t0 = time.perf_counter()

        if not self.cfg.manifest_path and not self.cfg.corpus_root:
            msg = "Set manifest_path or corpus_root for V5."
            raise ValueError(msg)

        source = self.cfg.manifest_path or self.cfg.corpus_root
        if source is None:
            msg = "Corpus source is required."
            raise ValueError(msg)

        t0 = time.perf_counter()
        assets = load_corpus(source, prepared_transcripts_path=self.cfg.prepared_transcripts_path)
        if not assets:
            msg = f"No videos found for source: {source}"
            raise ValueError(msg)
        logger.info("load_corpus: {} assets in {:.2f}s", len(assets), time.perf_counter() - t0)

        all_scenes: list[SceneRecord] = []
        all_fragments: list[FragmentRecord] = []
        t0 = time.perf_counter()
        asset_progress = tqdm(
            assets,
            desc="index assets",
            unit="video",
            disable=not self.cfg.show_progress,
        )
        for asset in asset_progress:
            asset_t0 = time.perf_counter()
            transcript_entries = self.transcript_provider.load_entries(asset)
            transcript_dt = time.perf_counter() - asset_t0

            frag_t0 = time.perf_counter()
            built = self.fragment_builder.build(asset, transcript_entries)
            frag_dt = time.perf_counter() - frag_t0

            n_entries = len(transcript_entries)
            n_frags = len(built.fragments) if built else 0
            logger.info(
                "asset {}: transcript={:.2f}s ({} entries), fragments={:.2f}s ({} frags)",
                asset.video_file,
                transcript_dt,
                n_entries,
                frag_dt,
                n_frags,
            )
            asset_progress.set_postfix_str(f"entries={n_entries} frags={n_frags}")
            if built is None:
                continue
            if self.cfg.visual_branch_enabled and asset.video_path:
                cache_dir = resolve_visual_frame_cache_dir(self.cfg.visual_frame_cache_dir)
                keyframe_paths = extract_fragment_keyframes(
                    asset.video_path,
                    built.fragments,
                    cache_dir=cache_dir,
                    jpeg_quality=self.cfg.visual_frame_jpeg_quality,
                )
                for fragment, keyframe_path in zip(built.fragments, keyframe_paths, strict=False):
                    if keyframe_path:
                        fragment.keyframe_paths = [keyframe_path]
            all_scenes.append(built.scene)
            all_fragments.extend(built.fragments)
        asset_progress.close()
        logger.info(
            "transcript+fragment total: {:.2f}s, {} scenes, {} fragments",
            time.perf_counter() - t0,
            len(all_scenes),
            len(all_fragments),
        )

        if not all_fragments:
            msg = "No transcript fragments were built. Provide transcripts or enable ASR fallback."
            raise ValueError(msg)

        self.scenes = all_scenes
        self.fragments = all_fragments
        self._rebuild_state()

        t0 = time.perf_counter()
        self._ensure_text_encoder()
        if self.text_encoder is None:
            msg = "Failed to initialize text encoder."
            raise RuntimeError(msg)
        logger.info("text_encoder init: {:.2f}s", time.perf_counter() - t0)

        t0 = time.perf_counter()
        scene_texts = [scene.scene_text or "[no dialogue]" for scene in self.scenes]
        if self._should_encode_scene_vectors():
            self.scene_text_vectors = self.text_encoder.encode_documents(scene_texts)
            logger.info("scene dense encoding: {} scenes in {:.2f}s", len(scene_texts), time.perf_counter() - t0)
        else:
            self.scene_text_vectors = np.array([], dtype=np.float32)
            logger.info("scene dense encoding skipped: strategy={}", self.cfg.dense_search_strategy)

        fragment_texts = [fragment.fragment_text or "[no dialogue]" for fragment in self.fragments]
        should_encode_fragment_vectors = not (
            self.cfg.retrieval_backend == "dense_flat"
            and self.cfg.dense_search_strategy == "scene_then_fragment"
            and self.text_encoder.device == "cpu"
        )
        if should_encode_fragment_vectors:
            t0 = time.perf_counter()
            self.fragment_text_vectors = self.text_encoder.encode_documents(fragment_texts)
            logger.info("dense encoding: {} fragments in {:.2f}s", len(fragment_texts), time.perf_counter() - t0)
        else:
            self.fragment_text_vectors = np.array([], dtype=np.float32)
            logger.info(
                "dense fragment encoding skipped on cpu-only scene search: strategy={} backend={}",
                self.cfg.dense_search_strategy,
                self.cfg.retrieval_backend,
            )

        if self.cfg.visual_branch_enabled:
            if self.cfg.text_encoder_backend != "vllm_multimodal":
                msg = "visual_branch_enabled requires --text-encoder-backend vllm_multimodal."
                raise RuntimeError(msg)
            image_paths = [fragment.keyframe_paths[0] if fragment.keyframe_paths else None for fragment in self.fragments]
            cache_dir = resolve_visual_frame_cache_dir(self.cfg.visual_frame_cache_dir)
            t0 = time.perf_counter()
            self.fragment_visual_vectors = self.text_encoder.encode_document_images(image_paths)
            logger.info(
                "visual encoding: {} fragments in {:.2f}s (cache_dir={})",
                len(image_paths),
                time.perf_counter() - t0,
                cache_dir,
            )
        else:
            self.fragment_visual_vectors = np.array([], dtype=np.float32)
            logger.info("visual encoding skipped: visual_branch_enabled={}", self.cfg.visual_branch_enabled)

        t0 = time.perf_counter()
        self.word_bm25 = SparseBM25(word_tokenizer)
        self.word_bm25.fit(fragment_texts)
        self.char_bm25 = SparseBM25(char_trigram_tokenizer)
        self.char_bm25.fit(fragment_texts)
        self.scene_word_bm25 = SparseBM25(word_tokenizer)
        self.scene_word_bm25.fit(scene_texts)
        self.scene_char_bm25 = SparseBM25(char_trigram_tokenizer)
        self.scene_char_bm25.fit(scene_texts)
        logger.info(
            "sparse BM25 fit: {:.2f}s (fragments words={}, fragments trigrams={}, scenes words={}, scenes trigrams={})",
            time.perf_counter() - t0,
            len(self.word_bm25.vocab),
            len(self.char_bm25.vocab),
            len(self.scene_word_bm25.vocab),
            len(self.scene_char_bm25.vocab),
        )

        if self.cfg.retrieval_backend == "qdrant_hybrid":
            t0 = time.perf_counter()
            self._build_qdrant(force_rebuild=True)
            logger.info("qdrant index build: {:.2f}s", time.perf_counter() - t0)
        else:
            self.qdrant = None
            logger.info("qdrant index build skipped: backend={}", self.cfg.retrieval_backend)

        self._ensure_auxiliary_artifacts()
        self._refresh_search_service()

        logger.info("PIPELINE TOTAL: {:.2f}s", time.perf_counter() - pipeline_t0)

    def save_index(self, path: str) -> None:
        """Persist the built V5 index to disk.

        Args:
            path: Destination path for the serialized index.

        Raises:
            RuntimeError: If the pipeline has not been built yet.
        """
        if self.word_bm25 is None or self.char_bm25 is None:
            msg = "Run the pipeline before saving."
            raise RuntimeError(msg)
        t0 = time.perf_counter()
        save_index(
            self.scenes,
            self.fragments,
            self.scene_text_vectors,
            self.fragment_text_vectors,
            self.fragment_visual_vectors,
            self.word_bm25,
            self.char_bm25,
            self.memory_artifacts,
            self.topic_router_artifacts,
            self.ocr_artifacts,
            self.learned_fusion_artifacts,
            path,
        )
        logger.info("pipeline save_index: {:.2f}s -> {}", time.perf_counter() - t0, path)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        use_secondary_rerank: bool | None = None,
        use_cross_encoder_rerank: bool | None = None,
        use_learned_fusion: bool | None = None,
    ) -> list[SearchHit]:
        """Search the corpus and return top fragments in submission-ready format.

        Args:
            query: User query text.
            top_k: Optional override for the number of returned hits.
            use_secondary_rerank: Optional override for the lightweight reranker.
            use_cross_encoder_rerank: Optional override for the Qwen cross-encoder reranker.
            use_learned_fusion: Optional override for the lightweight learned fusion layer.

        Returns:
            Ranked fragment hits ready for submission or evaluation.

        Raises:
            RuntimeError: If the index or search-time models are not initialized.
        """
        if self.search_service is None:
            msg = "Index is not initialized."
            raise RuntimeError(msg)

        t0 = time.perf_counter()
        self._ensure_text_encoder()
        if use_cross_encoder_rerank is not False:
            self._ensure_reranker(force=use_cross_encoder_rerank is True)
        if self.text_encoder is None:
            msg = "Search models are not available."
            raise RuntimeError(msg)
        self._ensure_scene_vectors()
        self._ensure_auxiliary_artifacts()
        encoder_dt = time.perf_counter() - t0

        t0 = time.perf_counter()
        results = self.search_service.search(
            query,
            self.text_encoder,
            top_k=top_k,
            use_secondary_rerank=use_secondary_rerank,
            reranker=self.reranker,
            use_cross_encoder_rerank=use_cross_encoder_rerank,
            use_learned_fusion=use_learned_fusion,
        )
        if self.cfg.trace_search_logging:
            logger.info(
                "search: {:.4f}s (encoder_init={:.4f}s), query={!r}, {} results",
                time.perf_counter() - t0 + encoder_dt,
                encoder_dt,
                query[:80],
                len(results),
            )
        return results
