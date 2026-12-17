"""Chinese / CJK support: word counting, chunking, bigram query parsing, FTS indexing, highlight mapping and migration."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from contextsearch import Engine
from contextsearch.chunking import RecursiveChunker, chunk_document, count_words
from contextsearch.cjk import FTS_SPACER, fts_text, has_cjk, strip_highlight
from contextsearch.readers import Page, ParsedDocument
from contextsearch.retrieval import build_snippet, parse_query
from contextsearch.store import HL_CLOSE, HL_OPEN, Store
from tests.conftest import make_settings, write_text

# ---------------------------------------------------------------------------- helpers


def _zh_prose(sentences: int = 14) -> str:
    stems = [
        "本店支持七天无理由退货",
        "商品需要保持未拆封状态并且配件齐全",
        "质量问题十五日内可以申请退换货",
        "往返运费由商家承担",
        "退货入库后三个工作日内原路退回",
        "节假日顺延处理",
    ]
    out = []
    for i in range(sentences):
        out.append(f"{stems[i % len(stems)]}，这是第{i + 1}句说明。")
    paragraphs = ["".join(out[i : i + 4]) for i in range(0, len(out), 4)]
    return "\n\n".join(paragraphs)


# ---------------------------------------------------------------------------- cjk helpers


def test_word_count_counts_cjk_characters_and_latin_words_alike():
    assert count_words("七天无理由退货。") == 7
    assert count_words("退货 policy v2") == 4
    assert count_words("，。！？") == 0


def test_fts_text_separates_cjk_from_neighbouring_word_characters_only():
    assert fts_text("plain english stays") == "plain english stays"
    assert fts_text("退货政策") == FTS_SPACER.join("退货政策")
    assert fts_text("iPhone15退货") == "iPhone15" + FTS_SPACER + "退" + FTS_SPACER + "货"
    assert fts_text("退货。") == "退" + FTS_SPACER + "货。"
    assert has_cjk("退货") and not has_cjk("abc")


def test_strip_highlight_restores_text_and_merges_adjacent_cjk_spans():
    text = "本店支持七天无理由退货。"
    indexed = fts_text(text)
    marked = indexed.replace("退", f"{HL_OPEN}退{HL_CLOSE}").replace("货", f"{HL_OPEN}货{HL_CLOSE}")
    plain, spans = strip_highlight(marked, HL_OPEN, HL_CLOSE)
    assert plain == text
    assert [plain[s:e] for s, e in spans] == ["退货"], "two marked CJK tokens become one span"


def test_strip_highlight_keeps_ascii_highlights_unchanged():
    text = "退货 policy applies"
    marked = text.replace("policy", f"{HL_OPEN}policy{HL_CLOSE}")
    plain, spans = strip_highlight(marked, HL_OPEN, HL_CLOSE)
    assert plain == text and [plain[s:e] for s, e in spans] == ["policy"]


# ---------------------------------------------------------------------------- chunking


def test_chinese_text_is_split_on_sentence_ends_within_budget():
    text = _zh_prose()
    spans = RecursiveChunker().split(text, chunk_words=60, overlap_words=30, min_words=15)
    assert len(spans) > 2
    covered: set[int] = set()
    for start, end in spans:
        chunk = text[start:end]
        assert text[end - 1] in "。", f"chunk ends mid-sentence: {chunk[-12:]!r}"
        assert not chunk[0].isspace() and not chunk[-1].isspace()
        assert count_words(chunk) <= 60 + 15, "target plus a merged short tail"
        covered.update(range(start, end))
    missing = [i for i, ch in enumerate(text) if not ch.isspace() and i not in covered]
    assert not missing, f"{len(missing)} characters are not covered by any chunk"
    # consecutive chunks overlap when overlap_words is set
    assert any(spans[i][1] > spans[i + 1][0] for i in range(len(spans) - 1))


def test_chunk_document_keeps_chinese_offsets_and_word_counts(tmp_path):
    settings = make_settings(tmp_path, chunk_words=30, chunk_overlap_words=6, chunk_min_words=10)
    text = "本店支持七天无理由退货。退货运费由买家承担；质量问题由商家承担运费。"
    doc = ParsedDocument(pages=[Page(1, text)])
    chunks = chunk_document(doc, settings)
    assert len(chunks) >= 2, "a 32-character Chinese paragraph with a 30-word budget must split"
    for chunk in chunks:
        assert text[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.word_count == count_words(chunk.text)
        assert chunk.word_count > 1


def test_mixed_text_keeps_latin_words_whole_and_ends_on_sentence_boundaries():
    text = "使用 TypeScript 和 FastAPI 构建服务。" * 6
    assert count_words(text) == 9 * 6
    indexed = fts_text(text)
    assert "TypeScript" in indexed and "FastAPI" in indexed, "ASCII words must stay single tokens"
    spans = RecursiveChunker().split(text, chunk_words=20, overlap_words=4, min_words=5)
    assert len(spans) >= 2
    covered: set[int] = set()
    for start, end in spans:
        assert text[end - 1] == "。"
        covered.update(range(start, end))
    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())


# ---------------------------------------------------------------------------- lexical query parsing


def test_parse_query_expands_cjk_runs_into_bigrams():
    parsed = parse_query("七天无理由退货")
    assert parsed.terms == ["七天", "天无", "无理", "理由", "由退", "退货"]
    assert parse_query("退货政策").terms == ["退货", "货政", "政策"]
    assert parse_query("iphone退货").terms == ["iphone", "退货"]
    assert parse_query("退").terms == ["退"]
    assert parse_query("七天无理由退货").phrases == []


def test_parse_query_marks_cjk_terms_for_the_cjk_aware_index():
    expression = parse_query("退货").expression("AND")
    assert expression == f'"退{FTS_SPACER}货"'
    assert parse_query("refund 退货").expression("AND") == f'"refund" AND "退{FTS_SPACER}货"'


def test_parse_query_caps_absurdly_long_cjk_queries():
    parsed = parse_query("退" * 500)
    assert len(parsed.terms) <= 64


# ---------------------------------------------------------------------------- snippets


def test_snippet_falls_back_to_substring_spans_for_cjk_terms():
    text = "本店支持七天无理由退货。"
    snippet, spans = build_snippet(text, None, ["退货"], max_chars=500)
    assert snippet == text
    assert [snippet[s:e] for s, e in spans] == ["退货"]


def test_snippet_with_fts_highlight_on_indexed_cjk_text_maps_back_to_chunk():
    text = "本店支持七天无理由退货。"
    marked = fts_text(text).replace("退", f"{HL_OPEN}退{HL_CLOSE}").replace("货", f"{HL_OPEN}货{HL_CLOSE}")
    snippet, spans = build_snippet(text, marked, ["退货"], max_chars=500)
    assert snippet == text
    assert [snippet[s:e] for s, e in spans] == ["退货"]


# ---------------------------------------------------------------------------- engine integration


def test_engine_lexical_search_finds_chinese_documents(engine, tmp_path):
    docs = tmp_path / "docs"
    write_text(
        docs,
        "退货政策.md",
        """
        # 退货政策

        本店支持七天无理由退货。退货运费由买家承担。退货入库后三个工作日内原路退回。

        ## 质量问题

        签收十五日内出现质量问题的，可申请退换货，往返运费由商家承担。
        """,
    )
    write_text(
        docs,
        "保修条款.md",
        """
        # 保修条款

        整机保修一年，主要部件保修三年。人为损坏、进水不在保修范围内。
        """,
    )
    _, job = engine.add_folder(str(docs))
    assert job.wait(60) and job.status == "done"

    hits = engine.search("七天无理由退货", strategy="lexical").hits
    assert hits and hits[0].document.filename == "退货政策.md"
    first = hits[0]
    assert first.evidence["lexical"]["matched_terms"], "CJK tokens must be marked as matched terms"
    assert "退货" in first.evidence["lexical"]["covered_terms"]
    assert any(first.snippet[s:e] == "七天无理由退货" for s, e in first.highlights)

    hits = engine.search("保修三年", strategy="lexical").hits
    assert hits and hits[0].document.filename == "保修条款.md"
    assert all(h.document.filename != "退货政策.md" for h in hits)

    # a query whose words span clauses gets the partial-match (OR) fallback ranked lower
    hits = engine.search("进水保修吗", strategy="lexical").hits
    assert hits and hits[0].document.filename == "保修条款.md"
    assert engine.search("不存在的关键词组合", strategy="lexical").hits == []


def test_engine_indexes_chinese_chunks_and_dense_paths_still_work(engine, tmp_path):
    docs = tmp_path / "docs"
    write_text(docs, "long.md", _zh_prose())
    _, job = engine.add_folder(str(docs))
    assert job.wait(60) and job.status == "done"
    docs_list, _ = engine.store.list_documents()
    doc = next(d for d in docs_list if d.filename == "long.md")
    assert doc.chunks >= 2, "Chinese text must produce multiple chunks"
    hits = engine.search("质量问题十五日内退换货", strategy="hybrid").hits
    assert hits and hits[0].document.filename == "long.md"


# ---------------------------------------------------------------------------- legacy databases


def test_legacy_external_content_fts_is_migrated_on_open(tmp_path):
    settings = make_settings(tmp_path)
    docs = tmp_path / "docs"
    write_text(docs, "doc.md", "# 退货\n\n本店支持七天无理由退货。")

    engine = Engine(settings, configure_logs=False)
    engine.start(warm=False)
    _, job = engine.add_folder(str(docs))
    assert job.wait(60)
    engine.close()

    # Rewind the database to the pre-CJK layout: external-content FTS over raw chunk text.
    con = sqlite3.connect(settings.db_path)
    con.executescript(
        """
        DROP TRIGGER chunks_ai; DROP TRIGGER chunks_ad; DROP TRIGGER chunks_au;
        DROP TABLE chunks_fts;
        CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='id', tokenize='porter unicode61');
        CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
        CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
        CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text); INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
        INSERT INTO chunks_fts(rowid, text) SELECT id, text FROM chunks;
        """
    )
    con.commit()
    con.close()

    reopened = Engine(settings, configure_logs=False)
    reopened.start(warm=False)
    try:
        sql = reopened.store.conn.execute("SELECT sql FROM sqlite_master WHERE name='chunks_fts'").fetchone()[0]
        assert "content='chunks'" not in sql, "legacy table definition must be replaced"
        assert reopened.store.conn.execute("SELECT count(*) FROM chunks_fts").fetchone()[0] == 1
        hits = reopened.search("七天无理由退货", strategy="lexical").hits
        assert hits and hits[0].document.filename == "doc.md"
    finally:
        reopened.close()


# ---------------------------------------------------------------------------- store guard


def test_extracting_search_text_survives_raw_fts_queries(tmp_path):
    store = Store(Path(tmp_path) / "contextsearch.db")
    try:
        assert store.conn.execute("SELECT cjk_split(?)", ("退货",)).fetchone()[0] == f"退{FTS_SPACER}货"
    finally:
        store.close()
