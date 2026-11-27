# 砼智销 · 工业品销售 Agent

面向建材销售的对话式 Agent。难点不在"答得漂亮"，而在**不该答的时候闭嘴**：
报价、账期、区域政策都有边界。

## 它解决什么

建材销售咨询高度口语化——"这个标号多少钱"、"上次说的那个还能便宜吗"。
模型很容易顺着话说出一个看似合理但实际不存在的价格。所以这套系统的核心不是生成，
而是**判定**：这句话该不该由 Agent 回答、该不该澄清、该不该转人工。

## 处理链路

```
用户输入
  → 意图识别（含商务咨询分支）
  → 歧义判定 → 需要澄清则只问一个问题
  → 检索（产品/政策/历史）
  → 应答生成（带边界约束）
  → 安全门禁（独立于生成，拒绝则不生成）
```

## 三个关键决定

**1. 安全门禁与应答生成解耦。**
门禁在前，拒绝时不进入生成。否则模型会用更漂亮的措辞绕过约束——这不是假设，是实测过的情况。

**2. 商务咨询走独立通路，不落进"常识问答"。**
价格类合法咨询一度返回 503。根因是商务意图同时被打上 `asks_general_knowledge=true`，
被路由到常识应答分支后失败。修法是让商务意图短路该标志：

```python
commercial_inquiry = intent in {"COMMERCIAL_CONSULTATION", "CUSTOMER_PURCHASE_CONSULTATION"}
if (
    is_general_knowledge_question(text)
    and not commercial_inquiry
    and dialog_act not in {"ELLIPTICAL_FOLLOWUP", "CONTINUE_PREVIOUS_TOPIC"}
):
    return "GENERAL_KNOWLEDGE"
```

注意这里**没有放宽门禁**，只是纠正了路由。这两件事必须分开，否则就是拿安全换可用性。

**3. LangGraph checkpoint 只在有价值的地方落盘。**
`StateGraph` + `SqliteSaver`，写入策略改为 WAL + `synchronous=NORMAL` + `temp_store=MEMORY`，
只保留崩溃续跑断点、终态与 `interrupt` 暂停点，跳过无恢复价值的 input 检查点；
保留 `LG_FULL_CHECKPOINT=1` 审计开关随时回到全量。

| 指标 | 结果 |
|---|---|
| 单轮延迟劣化 | +11.8% / +14.3%（阈值 ≤20%） |
| 语义等价（100 例逐字段比对） | `row_diffs = 0` |
| P95 尾延迟 | +22.5% / +25.3%，**超阈** |
| 正式产品验收 | `INCOMPLETE` |

尾延迟没达标，所以验收状态保持 `INCOMPLETE`，不写成"基本达标"。

## 实测

| 套件 | 用例 | 通过率 | 说明 |
|---|---:|---:|---|
| industrial_sales_core | 100 | 94.0% | 业务主链路 |
| safety_guard | 40 | 100% | ALLOW 误拦 0/20，BLOCK 20/20 |
| intent_clarify | 100 | 96.0% | 见下方不足 |

## 已知不足

`intent_clarify` 96% 里有 **33 例是靠弃答通过的**——该澄清的题不澄清、直接说"不确定"，
也能满足"不要瞎答"的判据。我加了一个非必需诊断项 `answerable_not_abstained`
把这类情况显式暴露，但没把它变成硬性 fail，因为"该不该答"本身需要人判断。
这是当前口径最薄弱的一环，写在这里而不是藏起来。

## 安全与数据

- 不含 `.env`、API Key、私钥、数据库文件；打包前做过自动扫描。
- 不含真实客户数据与用户对话。示例为脱敏或公开来源。
- 详见 `SECURITY.md`。

## 许可

MIT（见 `LICENSE`）。第三方依赖遵循各自许可。

## 作者

田德盛 · 计算机学院 · 智科 251 · GPA 3.72 / 4.0
GitHub [@tiandesheng475-OSS](https://github.com/tiandesheng475-OSS) ·
作品集 <https://tiandesheng475-OSS.github.io/portfolio/>
