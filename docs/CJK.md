# 中文检索增强（CJK support）

本文说明本仓库相对上游 v3.0.0 的改动：为什么改、怎么改、如何验证，以及已知边界。

## 1. 问题

中文和日文没有空格，上游面向拉丁文本的两处假设在中文语料上同时失效：

| 位置 | 上游行为 | 后果 |
| --- | --- | --- |
| `store.py` 的 FTS5 表 `tokenize='porter unicode61'` + `lexical.py` 的查询解析 | `unicode61` 把连续字母/数字/汉字视为一个 token，一段没有标点的中文整句是 **1 个 token** | 查询 `退货` 无法命中正文里的 `本店支持七天无理由退货`；示例语料 18 条中文查询 recall@10 = **0.000** |
| `chunking.py` 的 `\S+` 分词、`text.split()` 词数、`[.!?]` 句末 | 整段中文被算作 1 个"词"；`。！？` 不触发句末 | 长文档不切块（或只按 `chunk_words` 截断），短文档整篇 1 块，`word_count` 失真 |

基线复现（上游代码，改造前）：

```text
chunks per doc: 8 篇文档 -> 8 chunks（每篇 1 块，word_count = "整篇 1 个词"）
strategy  recall@k   mrr@k   ndcg@k   latency
lexical     0.000   0.000    0.000      0.1 ms
```

## 2. 设计

不引入分词依赖（jieba 等），全部改动保持在标准库 + SQLite 内置能力内。

### 2.1 索引层：CJK 字符级 token 化

`contextsearch/cjk.py::fts_text` 在以下位置插入不可见分隔符 `U+2063`（INVISIBLE SEPARATOR）：

- 两个相邻"词字符"（`\w`，含汉字/字母/数字）中，至少一个是 CJK 字符时。

效果：

```text
原文         退货政策 v2
入库 FTS     退⁣货⁣政⁣策 v2      （⁣ 为 U+2063）
token        [退, 货, 政, 策, v2]     （unicode61 把 U+2063 当作分隔符）
```

- 英文单词、数字保持完整，`porter` 词干仍然生效（`returns` → `return`）；
- 标点本身是分隔符，不需要额外处理；
- `U+2063` 不是空白字符，因此去掉它即可无损还原原文（见 2.2）。

`chunks_fts` 从"外部内容表"改为普通 FTS5 表（自存一份转义文本），触发器改为：

```sql
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, tokenize='porter unicode61');
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, cjk_split(new.text));
END;
```

`cjk_split` 是 `Store._prepare` 在每条连接上注册的 SQL 函数（`fts_text` 的包装，`deterministic=True`）。
`chunks.text` 始终保存原始逐字切片，结果里的 `char_start/char_end`、页面查看器不受影响。

### 2.2 查询层：bigram 展开 + 短语匹配

- 纯英文查询：行为与上游完全一致（解析、AND→OR 兜底、`prefix_last`）。
- 连续 CJK 片段展开为重叠 bigram：`七天无理由退货` → `七天 天无 无理 理由 由退 退货`；单字查询保持单字；中英混排按脚本边界拆开（`iphone退货` → `iphone`、`退货`）。
- 每个 term 仍用双引号包成 FTS5 短语，并套用 `fts_text`：`退货` → `"退⁣货"`。由于索引里每个汉字是独立 token，短语匹配等价于"这两个字相邻出现"，即精确子串。
- 全部 bigram 先 AND（等价于整串连续出现），不足 `limit` 时再用 OR 兜底：命中的 bigram 越多 BM25 分越高，`智` 这种只匹配一个字的噪声结果排在后面。
- 超长查询最多取前 64 个 term（`_MAX_TERMS`），避免病态查询把 MATCH 表达式撑爆。

### 2.3 分块

- `_WORD` 改为：`[单个 CJK 字符]` 或 `[连续非空白非 CJK 字符]`。这样每个汉字是一个可切分单位，英文单词仍完整。
- `count_words()`：拉丁词计 1、汉字计 1、孤立标点计 0。用于 `chunk.word_count`、`_merge_short_tail`、单元词数累计。
- 句末集合加入 `。！？；…` 及全角收尾符（`”’」』）》】` 等）；`。` 跑在独立 token 上也能命中 `_SENTENCE_END`。
- `CHUNKING_ALGORITHM_VERSION` 1 → 2：分块语义变了，`chunking_signature` 随之变化，已有文档在下次 `sync` / `reindex` 时会自动按新的方式重新切块（上游自带机制）。

`chunk_words=200, chunk_overlap_words=30` 的默认参数下，中文约 200 字一块、相邻块重叠约 30 字。

### 2.4 高亮与 snippet

FTS5 的 `highlight()` 返回的是**索引里的转义文本**（带 `U+2063`、且每个汉字被单独标记）。`cjk.strip_highlight(marked, open, close)`：

1. 去掉标记得到高亮 span 序列；
2. 丢弃 `U+2063`，剩余字符拼起来就是原始 chunk 文本（`build_snippet` 里仍保留 `plain != text` 的兜底校验）；
3. 相邻的 span（如 `退` 与 `货` 各自被标记）合并成一个 `退货` span。

`snippet`、`char_start/char_end`、`highlights` 三个字段对中文都和英文一样准确，前端页面查看器无需改动。
`build_snippet` 无 FTS 高亮时的 `_term_spans` 补了 CJK 分支：直接子串匹配，不用 `\b` 词边界。

### 2.5 旧库迁移

`Store._init_schema` 检测 `sqlite_master` 里 `chunks_fts` 的 SQL：若含 `content='chunks'`（上游的外部内容布局），则在同一事务里删触发器、删表、按新 DDL 重建，并用 `cjk_split(text)` 从 `chunks` 全量回填。整个过程在 `Store(...)` 构造时完成，业务侧无感知。

## 3. 评测

语料：`examples/zh-docs/`（8 篇家电售后文档，2.1k 字）；标注：`examples/labels-zh.json`（18 条口语化中文查询，包含跨文档共享词如"保修""运费""发票"）。

```bash
python -m contextsearch --data-dir .data --profile testing index examples/zh-docs
python -m contextsearch --data-dir .data --profile testing eval examples/labels-zh.json --strategies lexical
```

| 指标（k=10） | 改造前 | 改造后 |
| --- | ---: | ---: |
| recall@10 | 0.000 | 1.000 |
| MRR@10 | 0.000 | 0.972 |
| nDCG@10 | 0.000 | 0.980 |
| 8 篇文档切出 chunk 数 | 8 | 14 |
| 平均查询延迟 | 0.1 ms | 1.0 ms（bigram 短语查询，可接受） |

唯一未命中 Top1 的查询是 `进水了还能保修吗`：`换货与维修.md`（"人为损坏（如进水…）的维修费用由用户承担"）排第 1，标注的 `保修条款.md`（"人为损坏、进水…不在保修范围内"）排第 2，两篇都确实在讲进水，属于标注只选了一篇的边界情况，没有为指标回改标注。

## 4. 为什么不选别的方案

| 方案 | 不采用的原因 |
| --- | --- |
| FTS5 `trigram` tokenizer | 少于 3 个字符的查询（中文最常见的"退货""保修"是 2 字）无法匹配；同时丢失英文 `porter` 词干 |
| 只做 CJK 单字 unigram、不做 bigram | 召回够但精度差："的""保""修"等单字会把大量无关块拉进来；bigram 在几乎不增加实现复杂度的情况下拿回词序信息 |
| jieba 等分词器 | 增加词典依赖与部署成本，对未登录词（型号、品牌混排）不稳定；字符 bigram 不依赖词典，且与 FTS5 现有位置索引配合自然 |
| 单独建一张中文 FTS 表、按查询语言路由 | 中英混排查询（"iphone 退货"）需要合并两路结果；统一索引 + 空格化处理一套逻辑覆盖两种语言 |

## 5. 测试

`tests/test_cjk.py`（16 条）：

- `count_words` / `fts_text` / `strip_highlight` 的行为与边界（含中英混排、相邻 span 合并）；
- 中文分块：按句末切分、块内词数不超预算、偏移可还原、相邻块重叠、中英混排拉丁词不被拆；
- 查询解析：bigram 展开、单字、中英混排、短语/表达式生成、超长查询截断；
- snippet：有/无 FTS 高亮的两种路径；
- Engine 集成：中文文档检索命中与文档归属、高亮 span 对应原文子串、部分匹配（OR 兜底）排序、混合策略可用、`doc.chunks >= 2`；
- 旧版外部内容 FTS 表打开时自动迁移并可正常检索。

原有 37 条测试全部保持通过（共 53 passed）。

## 6. 已知边界与后续可做

- 简体/繁体不互相归一（`退货` 与 `退貨` 不互通）；需要时可加 OpenCC 或映射表。
- 中文没有停用词表，"的""了"等高频字会参与 bigram，长查询里贡献有限但无害。
- 单字查询（如"水"）是全字匹配，噪声偏大；需要时可在查询侧要求词长 ≥ 2 或结合 dense 分数。
- 本次只评测 lexical 路径；安装 `sentence-transformers` 后可用同一份 labels 跑 `dense`、`hybrid`、`hybrid+rerank` 对比（`examples/README.md` 的流程）。
- 若后续要做跨语言（中↔英）检索，需要多语 embedding（如 `BAAI/bge-m3`，已在 `embedding.py` 的 preset 里）。
