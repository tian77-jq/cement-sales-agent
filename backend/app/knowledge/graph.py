"""Cement knowledge graph traversal (read-only).

Chain: 设备 → 问题 → 原因 → 需要数据 → 解决方向 → 能力. Purely local domain
knowledge for Cement-SalesAgent; it never modifies AI-Knowledge-Base2.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

GRAPH_PATH = Path(__file__).with_name("cement_knowledge_graph.json")
CHAIN_STAGES = ("设备", "问题", "原因", "需要数据", "解决方向", "能力")


@dataclass(frozen=True)
class GraphProblem:
    id: str
    problem: str
    aliases: tuple[str, ...]
    causes: tuple[str, ...]
    required_data: tuple[str, ...]
    solution_directions: tuple[str, ...]
    capabilities: tuple[str, ...]


@dataclass(frozen=True)
class GraphNode:
    id: str
    name: str
    stage: str
    aliases: tuple[str, ...]
    problems: tuple[GraphProblem, ...]


@dataclass(frozen=True)
class KnowledgeGraph:
    domain: str
    equipment: tuple[GraphNode, ...]

    def _match_alias(self, text: str) -> GraphNode | None:
        best, best_len = None, 0
        for node in self.equipment:
            for alias in node.aliases:
                if alias and alias in text and len(alias) > best_len:
                    best, best_len = node, len(alias)
        return best

    def find_equipment(self, text: str) -> GraphNode | None:
        return self._match_alias(text or "")

    def trace(self, *, equipment: str | None = None, problem: str | None = None, text: str = "", limit: int = 2) -> list[dict[str, Any]]:
        haystack = " ".join(str(x) for x in (text, equipment, problem) if x)
        node = self._match_alias(haystack) or (self._match_alias(str(equipment)) if equipment else None)
        if node is None:
            return []
        problem_text = str(problem or "")
        chains: list[tuple[int, dict[str, Any]]] = []
        for index, item in enumerate(node.problems):
            score = 0
            if problem_text and (item.problem in problem_text or any(alias in problem_text for alias in item.aliases)):
                score += 2
            if any(alias in haystack for alias in item.aliases):
                score += 1
            if score == 0 and problem_text:
                continue
            chains.append((score * 10 - index, {
                "equipment": node.name,
                "production_stage": node.stage,
                "problem": item.problem,
                "causes": list(item.causes),
                "required_data": list(item.required_data),
                "solution_directions": list(item.solution_directions),
                "capabilities": list(item.capabilities),
                "node_id": node.id,
                "problem_id": item.id,
            }))
        chains.sort(key=lambda pair: pair[0], reverse=True)
        if not chains:
            chains = [(0, {
                "equipment": node.name,
                "production_stage": node.stage,
                "problem": node.problems[0].problem,
                "causes": list(node.problems[0].causes),
                "required_data": list(node.problems[0].required_data),
                "solution_directions": list(node.problems[0].solution_directions),
                "capabilities": list(node.problems[0].capabilities),
                "node_id": node.id,
                "problem_id": node.problems[0].id,
            })]
        return [chain for _, chain in chains[: max(1, limit)]]


@lru_cache(maxsize=2)
def load_graph(path: str | None = None) -> KnowledgeGraph:
    source = Path(path) if path else GRAPH_PATH
    raw = json.loads(source.read_text(encoding="utf-8"))
    nodes: list[GraphNode] = []
    for item in raw.get("equipment") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        problems: list[GraphProblem] = []
        for problem in item.get("problems") or []:
            if not isinstance(problem, dict) or not problem.get("id"):
                continue
            problems.append(GraphProblem(
                id=str(problem["id"]),
                problem=str(problem.get("problem") or ""),
                aliases=tuple(str(x) for x in (problem.get("aliases") or [])),
                causes=tuple(str(x) for x in (problem.get("causes") or [])),
                required_data=tuple(str(x) for x in (problem.get("required_data") or [])),
                solution_directions=tuple(str(x) for x in (problem.get("solution_directions") or [])),
                capabilities=tuple(str(x) for x in (problem.get("capabilities") or [])),
            ))
        nodes.append(GraphNode(
            id=str(item["id"]),
            name=str(item.get("name") or item["id"]),
            stage=str(item.get("stage") or ""),
            aliases=tuple(str(x) for x in (item.get("aliases") or [])),
            problems=tuple(problems),
        ))
    return KnowledgeGraph(domain=str(raw.get("domain") or "cement_industry"), equipment=tuple(nodes))


def trace_requirement(requirement: Any, message: str = "", limit: int = 2) -> list[dict[str, Any]]:
    graph = load_graph()
    return graph.trace(
        equipment=getattr(requirement, "equipment", None),
        problem=getattr(requirement, "problem", None),
        text=message,
        limit=limit,
    )
