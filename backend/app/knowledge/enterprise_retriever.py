"""Read-only enterprise evidence adapter for allow-listed local source cards.

This adapter is intentionally separate from the Knowledge API. It only activates
for an explicit Conch/海螺 query and returns source-preserving, bounded claims
from the checked-in enterprise asset layer. It is not a snapshot fallback and it
does not replace the Knowledge API for industry retrieval.
"""
from __future__ import annotations

from pathlib import Path
from zipfile import BadZipFile, ZipFile

import yaml
import re

from app.rag.schemas import EvidenceRecord
from app.knowledge.conch_ontology import relation_paths

ROOT = Path(__file__).resolve().parents[3]
CONCH_PROFILE = ROOT / "knowledge" / "enterprise" / "conch" / "company_profile.yaml"
CONCH_INDEX = ROOT / "knowledge" / "enterprise" / "conch" / "enterprise_index.yaml"
CONCH_PUBLISHED = ROOT / "knowledge" / "enterprise" / "conch" / "published_cards"
CONCH_PLATFORM_SOURCE = ROOT / "knowledge_staging" / "product" / "conch_digital_platforms_official.md"
CONCH_SOURCE_REGISTER = ROOT / "knowledge" / "enterprise" / "conch" / "sources" / "source_register.yaml"


def _pending_excerpt(value: str, limit: int = 180) -> str:
    text = " ".join(str(value or "").split())
    text = re.sub(r"\d+(?:\.\d+)?\s*%?", "[数值已省略]", text)
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    return text[:limit]


def search_local_enterprise_documents(query: str, *, entity: str = "CONCH", top_k: int = 10) -> list[dict]:
    """Read-only inventory/search over explicitly registered enterprise materials."""
    if entity != "CONCH" or not CONCH_SOURCE_REGISTER.is_file():
        return []
    try:
        register = yaml.safe_load(CONCH_SOURCE_REGISTER.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return []
    query_text = str(query or "").lower()
    output: list[dict] = []
    for source in register.get("sources") or []:
        title = Path(str(source.get("file") or source.get("inner_file") or source.get("id") or "")).name
        material = " ".join(str(value) for value in (title, source.get("knowledge_type"), source.get("runtime_note"), source.get("id")))
        if query_text and not any(term in (query_text + " " + material).lower() for term in ("海螺", "conch", "宣传", "云工", "pdf", "ppt", "资料", "材料", "文件", "source", "report", "solution", "数字化", "ai", "熟料", "烧成", "带式")):
            continue
        file_path = ROOT / str(source.get("file") or "") if source.get("file") else None
        archive_path = None
        if source.get("archive"):
            kind = str(source.get("knowledge_type") or "")
            name_hint = "宣传材料" if kind in {"enterprise_promotion_pdf", "media_reference_register"} else "相关数据"
            archive_path = next((item for item in ROOT.glob("*.zip") if name_hint in item.name), None)
        local_state = "LOCAL_FILE_NOT_FOUND"
        parsed_state = "UNAVAILABLE"
        title_display = title
        location = str(source.get("file") or source.get("archive") or "")
        file_type = Path(title).suffix.lstrip(".").upper() or str(source.get("knowledge_type") or "DOCUMENT").upper()
        if file_path and file_path.is_file():
            local_state = "LOCAL_FILE_FOUND"
            parsed_state = "INDEXED_AND_SEARCHABLE" if source.get("review_status") == "approved" else "PARSED_NOT_INDEXED"
            location = str(file_path.relative_to(ROOT))
        elif archive_path and archive_path.is_file():
            local_state = "LOCAL_FILE_FOUND"
            location = archive_path.name
            try:
                with ZipFile(archive_path) as zf:
                    names = zf.namelist()
                needle = ("云工" if "pdf" in str(source.get("knowledge_type")) else "数智化解决方案" if "ppt" in str(source.get("knowledge_type")) else "可信数字人" if "docx" in str(source.get("knowledge_type")) else "媒体报道")
                entry = next((name for name in names if needle in name), None)
                if entry:
                    title_display = Path(entry).name
                    location = f"{archive_path.name}!/{entry}"
            except (OSError, BadZipFile):
                pass
            status = str(source.get("review_status") or "")
            parsed_state = "PARSED_NOT_INDEXED" if "page_text_extracted" in status or "review_required" in status else "INDEXED_AND_SEARCHABLE" if "queryable" in status else "UNAVAILABLE"
        if local_state == "LOCAL_FILE_NOT_FOUND":
            continue
        status = str(source.get("review_status") or "unknown")
        approval = "APPROVED" if status == "approved" else "PENDING_REVIEW" if any(x in status for x in ("review", "signoff", "not_reviewed")) else "UNKNOWN_PROVENANCE"
        kind = str(source.get("knowledge_type") or "")
        display_titles = {
            "enterprise_promotion_pdf": "海螺云工大模型介绍宣传材料.pdf",
            "enterprise_solution_presentation": "海螺数字经济板块数智化解决方案.pptx",
            "digital_human_scenario": "可信数字人多模态互动（海螺）.docx",
            "media_reference_register": "媒体报道链接.xlsx",
        }
        title_display = display_titles.get(kind, title_display)
        source_organization = "未知（需核对原件封面/发布页）"
        source_url = source.get("source_url")
        if file_path and file_path.is_file() and file_path.suffix.lower() in {".md", ".html"}:
            try:
                body = file_path.read_text(encoding="utf-8")
                if body.startswith("---"):
                    _, frontmatter, _ = body.split("---", 2)
                    metadata = yaml.safe_load(frontmatter) or {}
                    source_organization = str(metadata.get("source_organization") or source_organization)
                    source_url = metadata.get("source_url") or source_url
            except (OSError, ValueError, yaml.YAMLError):
                pass
        summary = str(source.get("runtime_note") or source.get("knowledge_type") or "本地登记资料；摘要以已审核条目为准。")
        matched_sections: list[str] = []
        if kind == "enterprise_promotion_pdf":
            query_is_strength_prediction = any(term in query_text for term in ("熟料强度", "强度预测"))
            query_is_kiln_optimization = any(term in query_text for term in ("熟料烧成", "烧成", "回转窑", "窑系统"))
            topic_aliases = {
                "带式输送机": ("带式输送机", "带式输送", "输送设备", "输送带", "皮带输送"),
                "水泥生产": ("水泥生产", "水泥工艺", "生产优化", "熟料", "烧成", "粉磨", "生料", "能耗"),
            }
            if query_is_strength_prediction:
                # This query should point to the prediction material, not every
                # page that happens to mention production or digitalization.
                topic_terms = ["熟料强度", "强度预测", "预测模型", "质量预测"]
            elif query_is_kiln_optimization:
                topic_terms = ["熟料烧成", "烧成系统", "回转窑", "窑系统", "RTO", "APC", "全局寻优"]
            else:
                topic_terms = [
                    term for canonical, aliases in topic_aliases.items()
                    if any(alias in query_text for alias in aliases)
                    for term in aliases
                ] + [term for term in ("智能问答", "云工", "APC") if term.lower() in query_text]
            cards = []
            for card_path in sorted((ROOT / "knowledge" / "enterprise" / "conch" / "pending_cards").glob("CONCH_PENDING_PDF_PDF_PAGE_*.yaml")):
                try:
                    card = yaml.safe_load(card_path.read_text(encoding="utf-8")) or {}
                except (OSError, yaml.YAMLError):
                    continue
                content = str(card.get("content_summary") or "")
                page = str(card.get("page_or_section") or "")
                if topic_terms and any(
                    term in content or term == "带式输送机" and any(alias in content for alias in ("带式输送机", "带式输送", "皮带输送"))
                    for term in topic_terms
                ):
                    matched_sections.append(page)
                    cards.append(f"{page}: {_pending_excerpt(content, 220)}")
                elif not topic_terms and len(cards) < 3 and content.strip() and not any(marker in content for marker in ("未提取", "无 OCR", "未检测到文本")):
                    cards.append(f"{page}: {_pending_excerpt(content, 150)}")
            if cards:
                summary = "抽取文本摘要（待人工审核）：" + "；".join(cards[:3])
        elif kind == "enterprise_solution_presentation":
            raw_terms = [
                ("熟料强度", "强度预测", "预测模型", "熟料强度预测"),
                ("熟料烧成", "烧成", "回转窑", "窑系统", "RTO", "APC"),
                ("高效", "效率", "提效", "能效", "生产效率", "节能高效"),
                ("质量控制", "质量分析", "智能质量", "质量稳定"),
                ("水泥生产", "生产技术", "生产工艺", "粉磨"),
                ("智能制造", "智能工厂", "数字化", "工业互联网"),
            ]
            active_groups = [
                group for group in raw_terms
                if any(term.lower() in query_text for term in group)
            ]
            inner_name = Path(str(source.get("inner_file") or title)).name.lower()
            card_hits: list[tuple[int, str]] = []
            if active_groups:
                for card_path in sorted(CONCH_PUBLISHED.glob("*.yaml")):
                    try:
                        card = yaml.safe_load(card_path.read_text(encoding="utf-8")) or {}
                    except (OSError, yaml.YAMLError):
                        continue
                    if str(card.get("knowledge_type") or (card.get("evidence_metadata") or {}).get("knowledge_type") or "") != "enterprise_solution":
                        continue
                    if Path(str(card.get("source_file") or "")).name.lower() != inner_name:
                        continue
                    content = str(card.get("content_summary") or card.get("summary") or "")
                    score = sum(
                        1 for group in active_groups
                        if any(term.lower() in content.lower() for term in group)
                    )
                    section = str(card.get("page_or_section") or "")
                    if score and section:
                        card_hits.append((score, section))
            matched_sections = list(dict.fromkeys(section for _, section in sorted(card_hits, key=lambda item: (-item[0], item[1]))[:8]))
            if matched_sections:
                summary = "主题相关抽取页卡已找到；各页仍须按登记状态完成人工复核。"
        output.append({
            "title": title_display,
            "document_type": ("PPTX" if "pptx" in str(source.get("knowledge_type")) else "DOCX" if "docx" in str(source.get("knowledge_type")) else "PDF" if "pdf" in str(source.get("knowledge_type")) else "XLSX" if "workbook" in str(source.get("knowledge_type")) else file_type),
            "source_organization": source_organization,
            "source_url": source_url,
            "content_entity": "海螺相关企业（法律主体待逐份核验）",
            "location": location,
            "document_id": source.get("id"),
            "review_status": status,
            "approval_state": approval,
            "local_file_state": local_state,
            "index_state": parsed_state,
            "source_class": "PENDING_HUMAN_REVIEW" if approval != "APPROVED" else "LOCAL_ENTERPRISE",
            "source_type": "ENTERPRISE_OFFICIAL" if approval == "APPROVED" and source_url else "UNKNOWN_PROVENANCE",
            "summary": summary,
            "matched_sections": matched_sections,
            "formal_qa_eligible": approval == "APPROVED" and parsed_state == "INDEXED_AND_SEARCHABLE",
        })
    return output[:top_k]


def registered_conch_source_for_evidence(document: str = "", metadata: dict | None = None) -> dict | None:
    """Resolve a retrieved enterprise passage back to its governed source row.

    Knowledge API retrieval metadata and the local source register serve
    different purposes.  This lookup lets the application apply the stricter
    local review state when both refer to the same file; it never changes the
    register or the Knowledge API index.
    """
    metadata = metadata or {}
    if not CONCH_SOURCE_REGISTER.is_file():
        return None
    try:
        register = yaml.safe_load(CONCH_SOURCE_REGISTER.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None

    def normalized_name(value: object) -> str:
        return Path(str(value or "").replace("\\", "/")).name.casefold()

    candidates = {
        normalized_name(document),
        normalized_name(metadata.get("source_file")),
        normalized_name(metadata.get("source_archive")),
    } - {""}
    source_url = str(metadata.get("source_url") or "").strip()
    for source in register.get("sources") or []:
        registered_names = {
            normalized_name(source.get(key))
            for key in ("file", "inner_file", "archive")
            if source.get(key)
        } - {""}
        if candidates.intersection(registered_names) or (
            source_url and source_url == str(source.get("source_url") or "").strip()
        ):
            status = str(source.get("review_status") or "unknown")
            return {
                "document_id": str(source.get("id") or ""),
                "review_status": status,
                "approval_state": "APPROVED" if status == "approved" else "PENDING_REVIEW" if any(
                    marker in status for marker in ("review", "signoff", "not_reviewed")
                ) else "UNKNOWN_PROVENANCE",
                "source_organization": source.get("source_organization"),
                "registered_file": source.get("file") or source.get("inner_file") or source.get("archive"),
            }
    return None


def enterprise_document_context_rows(
    query: str,
    retrieved_evidence: list[EvidenceRecord],
    supporting_evidence: list[EvidenceRecord] | None = None,
) -> list[dict]:
    """Return only registered files tied to this retrieval plus topical pending candidates."""
    registered_rows = search_local_enterprise_documents(query, entity="CONCH", top_k=30)
    supporting = supporting_evidence or []
    evidence_keys = set()
    supporting_keys = set()
    for item in retrieved_evidence or []:
        metadata = getattr(item, "metadata", {}) or {}
        source = str(metadata.get("source_file") or item.document or "")
        evidence_keys.add(Path(source.replace("\\", "/")).name.casefold())
    for item in supporting:
        metadata = getattr(item, "metadata", {}) or {}
        source = str(metadata.get("source_file") or item.document or "")
        supporting_keys.add(Path(source.replace("\\", "/")).name.casefold())

    matched = []
    pending_candidates = []
    for row in registered_rows:
        names = {
            Path(str(row.get(key) or "").replace("\\", "/")).name.casefold()
            for key in ("location", "title", "document_id")
        }
        # Inventory locations may include an archive member. Compare its inner
        # file name too, while retaining the original source location for display.
        location = str(row.get("location") or "").replace("\\", "/")
        if "!/" in location:
            names.add(Path(location.split("!/", 1)[1]).name.casefold())
        overlap = names.intersection(evidence_keys)
        if overlap:
            row = dict(row)
            row["retrieved_this_turn"] = True
            row["supports_current_claim"] = bool(names.intersection(supporting_keys))
            matched.append(row)
        elif row.get("approval_state") != "APPROVED" and row.get("matched_sections"):
            row = dict(row)
            row["retrieved_this_turn"] = False
            row["supports_current_claim"] = False
            pending_candidates.append(row)
    return matched + pending_candidates


def local_enterprise_registry_available() -> bool:
    """Whether the read-only local source register can be queried right now."""
    if not CONCH_SOURCE_REGISTER.is_file():
        return False
    try:
        register = yaml.safe_load(CONCH_SOURCE_REGISTER.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(register.get("sources"), list)


def is_conch_query(text: str) -> bool:
    return any(marker in text for marker in ("海螺", "安徽海螺", "Conch", "conch"))


def conch_query_variants(query: str, *, limit: int = 3) -> list[str]:
    """Return bounded enterprise-specific retrieval queries, never claims.

    The raw utterance is always first. Added terms are retrieval vocabulary only;
    callers must keep them separate from customer facts and cited evidence.
    """
    raw = " ".join(str(query or "").split())
    if not raw:
        return []
    text = raw.lower()
    variants = [raw]
    production_topic = any(term in text for term in ("水泥", "熟料", "烧成", "生产", "粉磨", "回转窑", "窑系统"))
    strength_question = any(term in text for term in ("熟料强度", "强度预测"))
    kiln_question = any(term in text for term in ("熟料烧成", "窑系统", "回转窑", "烧成"))
    if strength_question and any(term in text for term in ("预测", "为什么", "为何", "意义", "作用", "模型")):
        variants.extend((
            "海螺 熟料强度预测 预测模型 质量异常 质量控制",
            "海螺 熟料强度 烧成 生料成分 配方优化 质量风险",
        ))
    elif kiln_question and any(term in text for term in ("优化", "技术", "控制", "如何", "怎么", "哪些")):
        variants.extend((
            "海螺 熟料烧成 RTO APC 回转窑 窑系统优化控制",
            "海螺 熟料烧成 能耗煤耗 生产优化 智能控制",
        ))
    elif production_topic and any(term in text for term in ("高效", "效率", "提效", "能效", "生产优化")):
        variants.extend((
            "海螺集团 工厂层面 智能制造 提升生产效率 全流程智能工厂",
            "海螺水泥 质量控制 生产执行系统 物流运输管理 产线协同 节能高效运行",
        ))
    if any(term in text for term in ("公开实践", "智能化实践", "数字化实践", "数字化转型", "智能制造")):
        variants.append("海螺集团 数字化转型 智能制造 水泥生产 管理协同")
    return list(dict.fromkeys(variants))[:max(1, min(int(limit), 4))]


def retrieve_conch_evidence(query: str, *, top_k: int = 3) -> list[EvidenceRecord]:
    """Return source-preserving profile claims and allow-listed local cards."""
    if not is_conch_query(query) or not CONCH_PROFILE.is_file():
        return []
    try:
        document = yaml.safe_load(CONCH_PROFILE.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return []

    records: list[EvidenceRecord] = []
    paths = relation_paths(query)
    index_name = "enterprise_index" if CONCH_INDEX.is_file() else "enterprise_asset_layer"
    # Published cards are local enterprise-index evidence. They are deliberately
    # loaded only from the index allow-list; deferred candidate cards never enter
    # the runtime path.
    try:
        index = yaml.safe_load(CONCH_INDEX.read_text(encoding="utf-8")) or {}
        published_ids = set((index.get("enterprise_index") or {}).get("published_cards") or [])
    except (OSError, yaml.YAMLError):
        published_ids = set()

    expanded_query = " ".join(conch_query_variants(query))
    search_text = expanded_query or query
    query_terms = [term for term in ("矿山", "采矿", "运输调度", "车辆", "设备", "数字化", "智能制造", "回转窑", "煤耗", "能源", "质量", "生产") if term in search_text]
    technical_energy_query = any(term in query for term in ("回转窑", "煤耗", "能耗", "熟料烧成", "烧成"))
    mining_query = any(term in query for term in ("矿山", "采矿", "矿车", "无人驾驶", "运输调度", "车铲协同"))
    energy_terms = ("回转窑", "熟料烧成", "煤耗", "能耗", "烧成", "APC", "RTO")
    published_records: list[EvidenceRecord] = []
    digital_markers = ("数字化", "智能制造", "智能工厂", "矿山", "生产管理", "工业互联网")
    general_intro_request = any(term in query for term in ("介绍", "企业概况", "企业情况")) and not any(
        term in query for term in digital_markers + ("生产技术", "生产工艺", "工艺技术", "技术优势")
    )
    business_intro_request = general_intro_request or any(term in query for term in ("业务", "主营", "从事", "企业介绍", "企业概况"))
    production_efficiency_request = (
        any(term in query for term in ("水泥", "熟料", "生产", "粉磨", "烧成"))
        and any(term in query for term in ("高效", "效率", "提效", "能效", "生产优化"))
        and not any(term in query for term in ("熟料烧成", "回转窑", "窑系统", "煤耗", "熟料强度"))
    )
    technical_practice_request = any(term in query for term in ("生产技术", "生产工艺", "工艺技术", "技术优势")) or production_efficiency_request or (
        "生产" in query and "技术" in query
    )
    enterprise_characteristic_request = any(term in query for term in ("特点", "最牛", "最厉害", "最突出", "厉害的地方", "值得关注")) and not any(
        term in query for term in ("产品特点", "产品特性", "产品性能", "水泥品种", "强度等级", "标号", "等级")
    )
    digital_intro_request = (
        any(term in query for term in digital_markers)
        and any(term in query for term in ("公开", "有哪些", "有哪些实践", "公开方向", "有哪些方向", "企业介绍", "介绍一下"))
        and not any(term in query for term in ("怎么做", "如何做", "方案", "路线", "实施", "改进"))
    )
    digital_production_practice_request = (
        any(term in query for term in digital_markers)
        and any(term in query for term in ("生产", "水泥", "熟料", "工厂"))
        and any(term in query for term in ("怎么", "如何", "怎样", "做法", "实践", "生产效率"))
    )
    source_intro_request = (
        business_intro_request or digital_intro_request or technical_practice_request
        or enterprise_characteristic_request or digital_production_practice_request
    )

    # The registered, source-reviewed public report contains useful enterprise
    # facts, while the profile claim above intentionally only describes the
    # scope of the card layer. For explicit company/digital-practice questions,
    # expose the matching source paragraph itself instead of presenting that
    # scope statement as an answer. The organization that published the page
    # and the entity discussed in a paragraph remain separate metadata fields.
    if CONCH_PLATFORM_SOURCE.is_file() and source_intro_request:
        try:
            source_text = CONCH_PLATFORM_SOURCE.read_text(encoding="utf-8")
            _, frontmatter, body = source_text.split("---", 2)
            source_meta = yaml.safe_load(frontmatter) or {}
            if source_meta.get("review_status") == "approved" and source_meta.get("source_url"):
                if business_intro_request:
                    wanted = ("海螺集团是我国最大的水泥建材企业集团之一",)
                elif technical_practice_request:
                    wanted = ("为此海螺集团进行了全方位的数字化转型实践", "具体而言，在智能系统平台方面")
                elif enterprise_characteristic_request:
                    wanted = ("为此海螺集团进行了全方位的数字化转型实践", "具体而言，在智能系统平台方面")
                elif any(term in query for term in ("矿山", "数字化矿山")):
                    wanted = ("具体而言，在智能系统平台方面",)
                else:
                    wanted = ("为此海螺集团进行了全方位的数字化转型实践", "具体而言，在智能系统平台方面")
                for line in body.splitlines():
                    paragraph = " ".join(line.split())
                    marker = next((start for start in wanted if paragraph.startswith(start)), None)
                    if not marker:
                        continue
                    records.append(EvidenceRecord(
                        document=str(source_meta.get("source_file") or CONCH_PLATFORM_SOURCE.name),
                        chunk_id="conch-public-source-paragraph-" + str(len(records) + 1),
                        content=paragraph,
                        score=0.94,
                        domain="cement_industry",
                        metadata={
                            "knowledge_type": "enterprise_profile",
                            "enterprise_id": "conch",
                            "retrieval_mode": "enterprise_local",
                            "source_file": str(source_meta.get("source_file") or CONCH_PLATFORM_SOURCE.name),
                            "source_url": source_meta.get("source_url"),
                            "source_organization": source_meta.get("source_organization"),
                            "source_type": "OFFICIAL_ENTERPRISE",
                            "mentioned_entity": "安徽海螺集团有限责任公司" if "海螺集团" in paragraph else "安徽海螺水泥股份有限公司",
                            "document_type": source_meta.get("document_type"),
                            "review_status": source_meta.get("review_status"),
                            "published_at": "2023-05-22（原报道刊发日期）",
                            "ontology_relation_paths": paths,
                            "index_name": "enterprise_asset_layer",
                        },
                    ))
        except (OSError, ValueError, yaml.YAMLError):
            pass

    for path in CONCH_PUBLISHED.glob("*.yaml") if published_ids else ():
        if path.stem not in published_ids:
            continue
        try:
            card = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        content = str(card.get("summary") or card.get("content_summary") or "").strip()
        if not content or query_terms and not any(term in content for term in query_terms):
            continue
        metadata = card.get("evidence_metadata") or {}
        knowledge_type = str(card.get("knowledge_type") or metadata.get("knowledge_type") or "")
        # Technical kiln/energy questions should not be represented by dialogue
        # transcripts when a published technical card is available.
        if technical_energy_query and knowledge_type == "digital_human_scenario":
            continue
        published_records.append(EvidenceRecord(
            document=str(card.get("source_file") or path.name),
            chunk_id=str(card.get("knowledge_id") or path.stem),
            content=content,
            score=0.88,
            domain="cement_industry",
            metadata={
                **metadata,
                "knowledge_type": knowledge_type,
                "enterprise_id": "conch",
                "retrieval_mode": "enterprise_local",
                "source_file": card.get("source_file"),
                "source_archive": card.get("source_archive"),
                "page_or_section": card.get("page_or_section") or metadata.get("page_or_section"),
                "source_organization": metadata.get("organization") or card.get("organization"),
                "review_status": metadata.get("review_status") or card.get("review_status"),
                "verification_status": card.get("verification_status"),
                "enterprise_index_published": path.stem in published_ids,
                "index_name": index_name,
                "ontology_relation_paths": paths,
            },
        ))
    sort_terms = energy_terms if technical_energy_query else tuple(query_terms)
    mining_terms = ("智慧矿山", "矿山", "采矿", "矿车", "无人驾驶", "运输调度", "车铲协同", "调度模块")
    published_records.sort(key=lambda item: (
        -(sum(term in item.content for term in sort_terms)
          + (3 * sum(term in item.content for term in mining_terms) if mining_query else 0)),
        item.document or "",
    ))

    for claim in document.get("claims") or []:
        if claim.get("source", {}).get("review_status") != "approved":
            continue
        source = claim.get("source") or {}
        statement = str(claim.get("statement") or "").strip()
        if not statement:
            continue
        source_title = "海螺集团数字化与智能化公开资料" if "group_digitalization" in str(source.get("file")) else "海螺水泥数字化平台与智能工厂公开报道"
        records.append(EvidenceRecord(
            document=str(source.get("file") or "conch_enterprise_claim"),
            chunk_id=str(claim.get("id") or "conch-claim"),
            content=f"{source_title}。水泥行业企业资料边界：{statement}",
            score=0.92,
            domain="cement_industry",
            metadata={
                "knowledge_type": "enterprise_profile",
                "enterprise_id": "conch",
                "retrieval_mode": "enterprise_local",
                "source_url": source.get("source_url"),
                "source_organization": source.get("source_organization"),
                "source_type": "OFFICIAL_ENTERPRISE",
                "document_type": source.get("document_type"),
                "review_status": source.get("review_status"),
                "source_file": source.get("file"),
                "ontology_relation_paths": paths,
                "index_name": index_name,
            },
        ))
    if source_intro_request and any(item.chunk_id.startswith("conch-public-source-paragraph-") for item in records):
        return records[:top_k]
    # Put a directly relevant published technical card first for explicit
    # kiln/energy queries; general enterprise queries retain profile-first order.
    if technical_energy_query and published_records:
        return (published_records[:top_k] + records)[:top_k]
    if mining_query and published_records:
        return (published_records[:top_k] + records)[:top_k]
    records.extend(published_records[:top_k])
    return records[:top_k]


def filter_conch_intro_evidence(query: str, evidence: list[EvidenceRecord]) -> list[EvidenceRecord]:
    """Keep only retrieved enterprise passages that substantively match the asked topic."""
    text = str(query or "")
    if any(term in text for term in ("矿山", "采矿", "矿车", "数字化矿山", "矿区")):
        markers = ("矿山", "采矿", "矿车", "采矿调度", "智慧矿山", "无人驾驶", "车铲协同")
    elif any(term in text for term in ("数字化", "智能制造", "智能工厂", "生产管理", "工业互联网")):
        markers = ("数字化", "智能制造", "智能工厂", "生产管理", "生产制造", "管理平台", "质量控制", "生产协同", "工业互联网")
    else:
        markers = ("水泥建材企业集团", "水泥是海螺集团的主导产业", "水泥制造", "水泥熟料", "水泥生产", "主营业务", "主要业务")
    relevant = [item for item in evidence if any(marker in (item.content or "") for marker in markers)]
    return relevant
