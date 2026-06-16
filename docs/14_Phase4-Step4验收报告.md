# Phase4-Step4 验收报告

**日期**：2026-06-02  
**范围**：Design Service + `POST /api/design`  
**验收脚本**：[`titanium-agent/scripts/verify_step4.py`](../titanium-agent/scripts/verify_step4.py)

---

## 验收结论

**通过，可进入 Step5（Agent Tool 签名）与 Step6（文档验收）。**

---

## 检查项

| # | 检查项 | 结果 | 说明 |
|---|--------|:----:|------|
| 1 | `design_service.design()` | ✅ | CVAE 采样 5 组 → 补零 → `prediction_service` → 排序 |
| 2 | 单点目标映射 | ✅ | `target` → `[v, v]` 传入 CVAE 条件网格 |
| 3 | `total_error` 升序 + `rank` 1..5 | ✅ | `strength_error + elongation_error` |
| 4 | `recommended_candidate` | ✅ | `rank == 1` |
| 5 | `composition` 22 元素 | ✅ | `expand_composition_to_platform` |
| 6 | 验证工艺 / 相变温度 | ✅ | `DESIGN_VERIFY_PROCESS=as-received`，882.0 |
| 7 | `POST /api/design` 非 501 | ✅ | HTTP 200，`DesignResponse` |
| 8 | 未改 CVAE / builder 算法 | ✅ | 仅 service 封装 |

---

## 实现要点

- **延迟 import**：`CompositionGenerator` 在 `get_generator()` 内导入，先 `get_predictor()` 再加载 torch，避免 macOS 上 ST 与 torch 导入顺序导致 segfault。
- **未新增** `ml/inverse/cvae_inference.py`（可选薄封装；当前直接调用 `inverse.cvae_generator`）。

---

## 交付物

| 文件 | 变更 |
|------|------|
| [`services/design_service.py`](../titanium-agent/services/design_service.py) | `design()`、`get_generator()`、排序逻辑 |
| [`api/design.py`](../titanium-agent/api/design.py) | 调用 service，映射 `DesignCandidate` |
| [`scripts/verify_step4.py`](../titanium-agent/scripts/verify_step4.py) | Step4 验收脚本 |

---

## 复现

```bash
cd titanium-agent
.venv/bin/python scripts/verify_step4.py
```

---

## 下一步

- **Step5**：`agent/tools.py` 绑定 prediction / design / sql 函数签名
- **Step6**：填写 `docs/08` 清单、更新 `models/README.md`
