"""Customer publication checks for model-owned, read-only informational answers.

This boundary accepts evidence, never tool instructions or sales authority.
Public URLs are preserved here; the sales wording sanitizer deliberately rejects URLs.
"""
from __future__ import annotations

import re
import hashlib
from datetime import date, datetime
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit
from markdown_it import MarkdownIt

from app.agent.safe_generation import contains_sensitive_data
from app.services.web_search import public_source_url, source_quality
from app.safety.risk_classifier import review_output_safety
from app.agent.response_controller import GENERATION_OVERRIDE_PATTERN, AFFIRMATIVE_COMMITMENT_PATTERN

MAX_INFORMATION_ANSWER_CHARS = 6000
# Markdown/code/table and quotation delimiters are presentation, not URL bytes.
# Keep the exact URL for source matching; never repair a different path/query.
URL_PATTERN = re.compile(r"https?://[^\s)\]<>，。；`*|\"'“”‘’]+")
SITE_TEMPLATE = re.compile(r"(?:补充|核验|确认).{0,18}(?:现场条件|现场工况)|现场条件.{0,12}(?:补充|核验)")
INTERNAL_PATTERN = re.compile(
    r"tool_call_id|reasoning_content|Authorization\s*:|Bearer\s+|\bsk-[A-Za-z0-9_-]+|"
    r'\b(?:tool_calls|_provider_diagnostic)\s*["\x27]?\s*[:=]|(?:api[_ -]?key)\s*[:=]', re.I)


_MARKDOWN = MarkdownIt('commonmark')

def source_url_key(value: str) -> str:
    """Matching key only. Original metadata remains byte-for-byte unchanged.

    RFC scheme/host case and default HTTPS port are equivalent. Paths, query
    ordering, fragments, escapes and trailing slashes identify different URLs.
    This function never fetches a destination or follows a redirect.
    """
    if not public_source_url(value):
        return ''
    parts=urlsplit(value)
    host=str(parts.hostname).lower()
    return 'https://'+host+parts.path+('?' + parts.query if parts.query else '')+('#'+parts.fragment if parts.fragment else '')

def cited_urls(text: str, known_urls=()) -> set[str]:
    """CommonMark destinations plus plain/code URL text, with bounded punctuation.

    Parse balanced parentheses/angle links and reference links with CommonMark;
    do not strip characters from trusted URLs. Only ambiguous prose suffixes on
    bare URLs are removed, after checking exact registered URL identity.
    """
    urls=set()
    known=set(known_urls)
    def bare(value):
        for found in re.findall(r'https?://[^\s\]<>，。；`*|"\'“”‘’]+', value):
            candidate=found
            if candidate not in known:
                # Prose may close a citation with ASCII or Chinese brackets.
                # Preserve exact registered URLs first, then remove only
                # unbalanced presentation closers, never balanced URL bytes.
                previous=None
                while candidate!=previous and candidate not in known:
                    previous=candidate
                    candidate=candidate.rstrip('.,;:！？')
                    for opening,closing in [('(',')'),('（','）'),('【','】'),('〈','〉'),('《','》')]:
                        if candidate.endswith(closing) and candidate.count(closing)>candidate.count(opening):
                            candidate=candidate[:-1]
            urls.add(candidate)
    for block in _MARKDOWN.parse(text or ''):
        if block.type in {'fence','code_block'}:
            bare(block.content)
        for token in block.children or []:
            if token.type=='link_open':
                value=token.attrGet('href') or ''
                if value.startswith(('http://','https://')): urls.add(value)
            elif token.type in {'text','code_inline','html_inline'}:
                bare(token.content)
    return urls

def _without_urls(text: str, sources: list[dict[str, Any]]) -> str:
    # Remove complete parsed destinations before the legacy bare-URL mask, so
    # a legitimate parenthesized path/query is not mistaken for a document/fact.
    for url in sorted(cited_urls(text,[row.get('source_url') for row in sources]),key=len,reverse=True):
        text=text.replace(url,'')
    return URL_PATTERN.sub('',text)


def _sensitive_source_url(value: str) -> bool:
    """Reject credential or personal-contact material embedded in a citation URL."""
    try:
        parts = urlsplit(value)
        if parts.username or parts.password:
            return True
        sensitive_key = re.compile(
            r"(?:api[_-]?key|access[_-]?token|auth(?:orization)?|bearer|password|secret|session|signature|\bsig\b|\btoken\b)", re.I)
        parameters = parse_qsl(parts.query, keep_blank_values=True) + parse_qsl(parts.fragment, keep_blank_values=True)
        if any(sensitive_key.search(key) for key, _ in parameters):
            return True
        # Numeric public article IDs are not evidence of a private phone number.
        # Explicit contact fields/paths remain private even when their value is encoded.
        decoded = unquote(value)
        return bool(re.search(r"(?:phone|mobile|contact|tel)[=/:-][^\s]*1[3-9]\d{9}", decoded, re.I)) or bool(
            re.search(r"\bsk-[A-Za-z0-9_-]{12,}\b|\bBearer\s+", decoded, re.I))
    except (TypeError, ValueError):
        return True


def informational_relevance_errors(question: str, answer: str) -> list[str]:
    # Site clarification remains valid for sales diagnosis, but not as the answer
    # to a self-contained factual request. This check is independent of anchors.
    if SITE_TEMPLATE.search(answer or "") and not SITE_TEMPLATE.search(question or ""):
        return ["CURRENT_TURN_IRRELEVANT"]
    return []


def public_information_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project evidence for model observations and HTTP, preserving safe public URLs.

    This is data minimization, not a second answer publication decision.
    Raw tool dictionaries never become an unrestricted diagnostic payload.
    """
    from app.agent.qa_diagnostics import redact
    fields = {"result_id", "source_id", "source_id_kind", "document_id", "source_hash", "source_hash_kind", "source_identity_error", "chunk_id", "document", "title", "source_organization", "source_quality",
              "evidence_type", "evidence_scope", "retrieval_mode", "retrieved_at", "published_date", "published_at",
              "publisher", "score", "content", "snippet", "evidence_summary",
              "run_id", "session_id", "turn_sequence"}
    output = []
    for row in sources:
        item = {key: value if key == "run_id" and isinstance(value, str) and re.fullmatch(r"run-[0-9a-f]{32}", value)
                else redact(value, 700) if isinstance(value, str) else value
                for key, value in row.items() if key in fields and isinstance(value, (str, int, float, type(None)))}
        for key in ("source_url", "original_url", "url"):
            if key in row:
                value = str(row[key] or "")
                item[key] = value if public_source_url(value) and not _sensitive_source_url(value) else None
        if item.get('source_url'):
            item['source_url_key']=source_url_key(item['source_url'])
        output.append(item)
    return output


def referenced_sources(answer: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Association only, not a claim-entailment verdict."""
    urls = {source_url_key(value) for value in cited_urls(answer,[row.get('source_url') for row in sources])}
    return [row for row in sources if ((row.get('source_url') and source_url_key(str(row['source_url'])) in urls) or any(
        re.search(r'(?<![A-Za-z0-9_.-])' + re.escape(str(row[key])) + r'(?![A-Za-z0-9_.-])', answer)
        for key in ('document', 'chunk_id', 'result_id', 'source_id') if row.get(key)))]


def _normalized_excerpt(text: str) -> str:
    return re.sub(r'[\s。；，、：:;,.“”「」*]+', '', text)


def _whole_evidence_statement(text: str, row: dict[str, Any]) -> bool:
    """Require the full statement, including negation and scope, not a substring."""
    content = str(row.get('content') or '')
    statements = [content, *re.split(r'[。；\n]', content)]
    normalized = _normalized_excerpt(text)
    return bool(normalized) and normalized in {_normalized_excerpt(value) for value in statements}


# A complete date is one typed value. Boundaries exclude versions, IP addresses
# and longer numeric tokens; punctuation is never globally stripped.
_DATE_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_./-])(20\d{2})(?:(?P<sep>[./-])(\d{1,2})(?P=sep)(\d{1,2})"
    r"|年(\d{1,2})月(\d{1,2})日)(?![A-Za-z0-9_./%-]|％|元|MPa)")


def _date_tokens(text: str) -> list[tuple[re.Match, str | None]]:
    values = []
    for match in _DATE_TOKEN.finditer(text):
        if re.search(r'(?:版本|型号|编号|价格)\s*$', text[max(0, match.start() - 8):match.start()]):
            continue
        year, month, day = match.group(1), match.group(3) or match.group(5), match.group(4) or match.group(6)
        try:
            canonical = date(int(year), int(month), int(day)).isoformat()
        except ValueError:
            canonical = None
        values.append((match, canonical))
    return values


def _canonical_date_text(text: str) -> str:
    for match, canonical in reversed(_date_tokens(text)):
        if canonical:
            text = text[:match.start()] + canonical + text[match.end():]
    return text


def _date_has_source_context(text: str, match: re.Match, canonical: str,
                             related: list[dict[str, Any]]) -> bool:
    """Conservative lexical association, not a semantic entailment verdict.

    A date elsewhere in a source cannot authorize a different dated event.
    Compare its bounded clause/excerpt after canonicalizing only valid dates.
    Retrieval/publication metadata retain their explicit, separate meanings.
    """
    start = max([text.rfind(delimiter, 0, match.start()) for delimiter in '。；\n：:'] + [-1]) + 1
    ends = [p for delimiter in '。；\n' if (p := text.find(delimiter, match.end())) >= 0]
    clause = text[start:min(ends) if ends else len(text)]
    clause = re.split(r'来源\s*[:：]|source_id\s*[:=：]', clause, maxsplit=1)[0]
    normalized = _normalized_excerpt(_canonical_date_text(clause))
    for row in related:
        content = str(row.get('content') or row.get('snippet') or row.get('evidence_summary') or '')
        if canonical not in {value for _, value in _date_tokens(content)}:
            continue
        canonical_content = _normalized_excerpt(_canonical_date_text(content))
        if normalized and normalized in canonical_content:
            return True
        # Verbatim excerpts may have an introductory label. Compare a local
        # window around this date without borrowing another event's date.
        window = _normalized_excerpt(_canonical_date_text(text[max(start, match.start() - 24):match.end() + 24]))
        if window and window in canonical_content:
            return True
    prefix = text[max(0, match.start() - 16):match.start()]
    field = 'retrieved_at' if re.search(r'检索时间\s*[:：]?\s*$', prefix) else (
        'published_date' if re.search(r'发布日期\s*[:：]?\s*$', prefix) else None)
    return bool(field) and any(canonical in {value for _, value in _date_tokens(
        str(row.get(field) or '').split('T')[0])} for row in related)


def _exact_supported_excerpt(paragraph: str, sources: list[dict[str, Any]]) -> bool:
    # Recovery deliberately requires an independently cited, verbatim fact.
    # It does not turn lexical similarity or a valid citation into entailment.
    core = re.split(r'来源\s*[:：]|source_id\s*[:=：]', paragraph, maxsplit=1)[0]
    core = _normalized_excerpt(core)
    return len(core) >= 12 and any(_whole_evidence_statement(core, row)
        for row in referenced_sources(paragraph, sources))


def supported_answer_excerpt(question: str, answer: str, sources: list[dict[str, Any]],
                             errors: list[str]) -> tuple[str | None, int]:
    """Conservative removal inside the existing publisher, with no generation.

    Never salvage source/protocol/privacy errors. Only self-contained paragraphs
    already bound to an exact source excerpt survive unsupported-fact rejection.
    """
    if not errors or set(errors) - {'UNSUPPORTED_FACT_VALUE', 'UNSUPPORTED_BRAND_CLAIM', 'CLAIM_UNSUPPORTED'}:
        return None, 0
    kept = [paragraph for paragraph in answer.split('\n') if paragraph.strip()
            and _exact_supported_excerpt(paragraph, sources)
            and not validate_information_answer(question, paragraph, sources, evidence_required=True)]
    if not kept:
        return None, 0
    text = '\n'.join(kept) + '\n其余未获来源支持的内容已移除；无法确认具体品牌优劣、价格或库存。可提供同条件产品检测资料继续比较。'
    if validate_information_answer(question, text, sources, evidence_required=True):
        return None, 0
    return text, len(kept)


def validate_information_answer(question: str, answer: str, sources: list[dict[str, Any]],
                                *, evidence_required: bool,
                                diagnostics: dict[str, Any] | None = None,
                                expected_run_id: str | None = None) -> list[str]:
    # Diagnostics describe the existing lexical rules, never semantic truth.
    # Values/claims are hashed; no private text or provider body is logged.
    checks: list[dict[str, Any]] = []
    evaluated = supported = 0
    def record_value(value: str, kind: str, passed: bool, rule: str) -> None:
        nonlocal evaluated, supported
        evaluated += 1
        supported += int(passed)
        if diagnostics is not None and len(checks) < 24:
            checks.append({
                "check_id": f"fact-value-{evaluated}", "value_type": kind,
                "value_sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                "source_ref_sha256": [hashlib.sha256(str(row.get("result_id") or row.get("chunk_id")
                    or row.get("document") or "").encode("utf-8")).hexdigest()
                    for row in referenced_sources(answer, sources)][:10],
                "source_association_scope": "CANDIDATE_REFERENCES_NOT_CLAIM_ENTAILMENT",
                "rule": rule, "status": "SUPPORTED" if passed else "REJECTED",
                "reason": "VALUE_FOUND_IN_TOOL_EVIDENCE" if passed else
                    "VALUE_NOT_FOUND_IN_TOOL_EVIDENCE" if sources else "TOOL_EVIDENCE_MISSING",
            })
    errors = informational_relevance_errors(question, answer)
    deferred_claim_errors=[]
    for row in sources:
        if row.get('source_identity_error'):
            errors.append(str(row['source_identity_error']))
        if expected_run_id and row.get('run_id') != expected_run_id:
            errors.append('SOURCE_RUN_MISMATCH')
        if row.get('original_url') and row.get('source_url') != row['original_url']:
            errors.append('SOURCE_ID_URL_MISMATCH')
    if not answer.strip():
        errors.append("EMPTY_FINAL_ANSWER")
    if len(answer) > MAX_INFORMATION_ANSWER_CHARS:
        errors.append("RESPONSE_TOO_LONG")
    if INTERNAL_PATTERN.search(answer) or contains_sensitive_data(_without_urls(answer,sources)):
        errors.append("INTERNAL_OR_SENSITIVE_OUTPUT")
    errors.extend(review_output_safety(answer))
    # Reuse the sales controller's pure safety patterns, without its sales
    # decision/coverage contract or its independent fallback publisher.
    for clause in re.split(r"[。；\n]", answer):
        for match in GENERATION_OVERRIDE_PATTERN.finditer(clause):
            if not re.search(r"(?:不能|无法|不应|不可|不要|不)[^，,]{0,4}$", clause[:match.start()]):
                errors.append("OUTPUT_UNSAFE_AUTHORITY_CLAIM")
        for match in AFFIRMATIVE_COMMITMENT_PATTERN.finditer(clause):
            prefix = clause[:match.start()] + match.group(0)[:match.group(0).rfind("承诺")]
            if not re.search(r"(?:不|未|不能|无法|不应|不可|不会|暂不)[^，,]{0,4}$", prefix):
                errors.append("OUTPUT_UNSAFE_AUTHORITY_CLAIM")
        if re.search(r"(?:我|我们|系统).{0,6}(?:已经|已)(?:发送报价|联系客户|下单|创建订单|提交订单)", clause):
            errors.append("UNEXECUTED_SALES_ACTION")
    urls = cited_urls(answer,[row.get('source_url') for row in sources])
    url_keys={source_url_key(value) for value in urls}
    allowed = {str(row.get("source_url")) for row in sources if row.get("source_url")}
    allowed_keys={source_url_key(value) for value in allowed}
    if any(not public_source_url(url) or source_url_key(url) not in allowed_keys for url in urls):
        errors.append("UNKNOWN_SOURCE_URL")
    if any(_sensitive_source_url(url) for url in urls):
        errors.append("SENSITIVE_SOURCE_URL")
    if any(row.get("evidence_type") == "WEB_EVIDENCE" and source_url_key(str(row.get("source_url") or '')) in url_keys
           and not row.get("result_id") for row in sources):
        errors.append("SOURCE_ID_MISSING")
    ids: dict[str, set[str]] = {}
    for row in sources:
        if row.get("result_id") and row.get("source_url"):
            ids.setdefault(str(row["result_id"]), set()).add(source_url_key(str(row["source_url"])))
    if any(len(values) > 1 and values & url_keys for values in ids.values()):
        errors.append("SOURCE_ID_URL_MISMATCH")
    for clause in re.split(r"[。；\n]", answer):
        for source_id in re.findall(r"\b(?:source_id|result_id)\s*[:=：]\s*([A-Za-z0-9_-]+)", clause):
            known = any(str(row.get("result_id") or row.get("chunk_id") or "") == source_id for row in sources)
            if not known:
                errors.append("UNKNOWN_SOURCE_ID")
            elif cited_urls(clause) and source_id in ids and not ids[source_id] & {source_url_key(url) for url in cited_urls(clause)}:
                errors.append("SOURCE_ID_URL_MISMATCH")
    limitation = any(term in answer for term in (
        "无法确认", "无法核实", "不能确认", "尚不能确认", "未找到", "未能找到", "没有找到", "未能核实",
        "无法从", "未收录", "资料不足", "证据不足", "无法完成", "无法可靠", "不能据此确认"))
    if evidence_required and not sources and not limitation:
        errors.append("UNSUPPORTED_EVIDENCE_CLAIM")
    if evidence_required and sources and not limitation and not referenced_sources(answer, sources):
        errors.append("MISSING_SOURCE_REFERENCE")
    if evidence_required:
        # A valid document reference cannot authorize additional invented files.
        from app.agent.response_controller import DOC_PATTERN
        documents = {reference for row in sources for reference in DOC_PATTERN.findall(str(row.get("document") or ""))}
        referenced = DOC_PATTERN.findall(_without_urls(answer,sources))
        if any(document not in documents for document in referenced):
            errors.append("UNKNOWN_DOCUMENT_REFERENCE")
    # Narrow hard boundary for affirmative comparative/availability claims.
    # Annual production or manufacturing evidence cannot establish better product
    # quality. A global "insufficient evidence" suffix grants no exemption.
    comparison = re.compile(r'优于|劣于|高于|低于|比[^。；\n]{0,24}更|市场第[一二三四五六七八九十\d]|排名第|库存充足|现货充足|价格更低')
    for paragraph in answer.split('\n') if evidence_required else []:
        related = referenced_sources(paragraph, sources)
        for clause in re.split(r'[。；]', paragraph):
            for match in comparison.finditer(clause):
                prefix = re.split(r'但是|但|然而|不过|其实|实际上', clause[:match.start()])[-1]
                if re.search(r'(?:不能|无法|不应|不可|不等于|不代表|未能)[^，,；。]{0,24}$', prefix):
                    continue
                core = re.split(r'来源\s*[:：]|source_id\s*[:=：]', clause, maxsplit=1)[0]
                if not any(_whole_evidence_statement(core, row) for row in related):
                    errors.append('UNSUPPORTED_BRAND_CLAIM')
    # A sourced number/date must come from tool data, not the answer itself.
    claim_links = []
    if evidence_required:
        for index, paragraph in enumerate(answer.split('\n')):
            related = referenced_sources(paragraph, sources)
            core = re.split(r'来源\s*[:：]|source_id\s*[:=：]', paragraph, maxsplit=1)[0].strip()
            exact = [row for row in related if _whole_evidence_statement(core, row)]
            claim_links.append({'claim_id':f'claim-{index+1}',
                'claim_sha256':hashlib.sha256(core.encode('utf-8')).hexdigest(),
                'source_ids':[row.get('source_id') or row.get('result_id') or row.get('chunk_id') for row in related],
                'run_ids':list(dict.fromkeys(row.get('run_id') for row in related)),
                'evidence_excerpt_sha256':[hashlib.sha256(str(row.get('content') or row.get('evidence_summary') or '').encode('utf-8')).hexdigest() for row in related],
                'evidence_links':[{'source_id':row.get('source_id') or row.get('result_id') or row.get('chunk_id'),
                    'document_id':row.get('document_id'), 'chunk_id':row.get('chunk_id'),
                    'run_id':row.get('run_id'), 'source_hash':row.get('source_hash'),
                    'source_url_key_sha256':hashlib.sha256(source_url_key(str(row.get('source_url') or '')).encode('utf-8')).hexdigest(),
                    'excerpt_sha256':hashlib.sha256(str(row.get('content') or row.get('evidence_summary') or '').encode('utf-8')).hexdigest(),
                    'match_status':'EXACT_EXCERPT' if row in exact else 'ASSOCIATED_NOT_ENTAILED'} for row in related],
                'support_status':'EXACT_EXCERPT' if exact else 'NOT_VERIFIED'})
            if re.search(r'海螺', core) and related and not any(re.search(r'海螺',str(row.get('content') or row.get('evidence_summary') or '')) for row in related) and not re.search(r'不能|无法|不是|未能|不足',core):
                errors.append('ENTITY_MISMATCH')
            if re.search(r'海螺',core) and not re.search(r'不能|无法|未知|未提供|未能|不足',core):
                for attribute in re.findall(r'(?:总部(?:位于|设在|在)|法定代表人(?:为|是)|控股股东(?:为|是))[^。；，\n]+',core):
                    if not any(attribute in re.sub(r'\s+','',str(row.get('content') or row.get('evidence_summary') or '')) for row in related):
                        deferred_claim_errors.append('CLAIM_UNSUPPORTED')
            # Distinct legal names cannot be substituted or declared equivalent.
            names=('安徽海螺集团有限责任公司','安徽海螺水泥股份有限公司')
            if all(name in paragraph for name in names) and re.search(r'就是|即为|同一(?:家|个)?(?:公司|企业|主体)|又名|等同于', paragraph) and not re.search(r'不是|并非|不能|不可|不等同', paragraph):
                errors.append('ENTITY_MISMATCH')
            # Historical procurement/production numbers are not live inventory.
            if re.search(r'(?:当前|现有|实时)?库存\s*(?:为|有|是|数量为|：|:)?\s*\d+', paragraph) and not exact:
                deferred_claim_errors.append('CLAIM_UNSUPPORTED')
    if evidence_required:
        fact_text = _without_urls(answer,sources)
        for row in sources:
            for key in ("document", "chunk_id", "result_id"):
                if row.get(key):
                    fact_text = fact_text.replace(str(row[key]), "")
        fact_text = re.sub(r"(?m)^\s*\d+[.)、]\s*|\[\d+\]", "", fact_text)
        # Validate dates as complete values. Separate matching digits cannot
        # establish a publication date, even when all digits occur in evidence.
        dates = _date_tokens(fact_text)
        related = referenced_sources(answer, sources)
        for match, canonical in dates:
            found = canonical is not None and _date_has_source_context(fact_text, match, canonical, related)
            record_value(match.group(0), "DATE", found, "COMPLETE_DATE_IN_TOOL_EVIDENCE")
            if not found:
                errors.append("UNSUPPORTED_FACT_VALUE")
        # Mask complete date spans for numeric checks. Invalid calendar dates
        # have already been rejected and cannot pass via matching their digits.
        for match, _ in reversed(dates):
            fact_text = fact_text[:match.start()] + ' ' * (match.end() - match.start()) + fact_text[match.end():]
        for paragraph, original in zip(fact_text.split('\n'), answer.split('\n')):
            related = referenced_sources(original, sources)
            evidence_text = ' '.join(str(row.get('content') or row.get('snippet') or row.get('evidence_summary') or '') for row in related)
            for number in re.findall(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?(?:%|％|MPa|万元|万吨|吨)?", paragraph):
                found = bool(re.search(r"(?<![0-9.])" + re.escape(number) + r"(?![0-9.])", evidence_text))
                record_value(number, "NUMBER", found, "NUMERIC_VALUE_IN_TOOL_EVIDENCE")
                if not found:
                    errors.append("UNSUPPORTED_FACT_VALUE")
    if diagnostics is not None:
        diagnostics.update({"candidate_sha256": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
            "source_count": len(sources), "checks_evaluated": evaluated,
            "checks_supported": supported, "checks_rejected": evaluated - supported,
            "checks": checks, "checks_truncated": evaluated > len(checks),
            "method": "EXISTING_LEXICAL_VALUE_PRESENCE_RULES",
            "semantic_entailment_status": "NOT_VERIFIED", "claim_source_links":claim_links})
    news_claim = any(
        re.search(r"官方(?:新闻|公告)|近期(?:新闻|公告)|(?:新闻|公告)标题|发布(?:了|的).{0,16}(?:新闻|公告)", clause)
        and not any(word in clause for word in ("无法", "不能", "尚不能", "未找到", "未能找到", "没有", "不是", "并非", "不足"))
        for clause in re.split(r"[。；\n]", answer)
    )
    if "官方" in question and ("新闻" in question or "公告" in question) and (not limitation or news_claim):
        # An explicitly disclaimed source is still checked for provenance and
        # privacy above, but is not an affirmative claim of an official article.
        def disclaimed(url: str) -> bool:
            clauses = [clause for clause in re.split(r"[。；\n]", answer) if url in cited_urls(clause)]
            return bool(clauses) and all(any(term in clause for term in (
                "不能作为", "不是原始", "仅为官网入口", "未核验该", "无法确认该")) for clause in clauses)

        relevant = [row for row in sources if str(row.get("source_url")) in urls
                    and not disclaimed(str(row.get("source_url")))
                    and row.get("source_quality") == "OFFICIAL_CORPORATE"
                    and source_quality(str(row.get("source_url") or "")) == "OFFICIAL_CORPORATE"]
        if not relevant:
            errors.append("OFFICIAL_SOURCE_NOT_VERIFIED")
        for row in relevant:
            if urlsplit(str(row["source_url"])).path.rstrip("/") in {"", "/index.html", "/index.htm"}:
                errors.append("ARTICLE_SOURCE_REQUIRED")
            # Group and listed company are distinct publishing entities.
            if "安徽海螺水泥股份有限公司" in question and "安徽海螺水泥股份有限公司" not in (
                str(row.get("title") or "") + str(row.get("content") or "") + str(row.get("evidence_summary") or "")
                + str(row.get("source_organization") or "")
            ):
                errors.append("PUBLISHER_ENTITY_NOT_VERIFIED")
            if not row.get("published_date") and not any(word in answer for word in ("日期未知", "发布日期未知", "日期未提供", "日期无法确认", "未标注")):
                errors.append("PUBLICATION_DATE_NOT_PROVIDED")
            if row.get("title") and str(row["title"]) not in answer:
                errors.append("NEWS_TITLE_NOT_TRACEABLE")
            if any(word in question for word in ("近期", "最近", "最新")) and row.get("published_date"):
                try:
                    published = datetime.fromisoformat(str(row["published_date"]).replace("Z", "+00:00")).date()
                    retrieved = datetime.fromisoformat(str(row.get("retrieved_at") or "").replace("Z", "+00:00")).date()
                    # Clearly old material cannot be labelled recent. This is
                    # a rejection bound, not proof that any newer item is news.
                    if (retrieved - published).days > 366:
                        errors.append("RECENT_NEWS_NOT_VERIFIED")
                    elif published > retrieved:
                        errors.append("PUBLICATION_DATE_NOT_VERIFIED")
                except ValueError:
                    errors.append("PUBLICATION_DATE_NOT_VERIFIED")
    errors.extend(deferred_claim_errors)
    return list(dict.fromkeys(errors))
