# Phase4-Step3 验收报告

**日期**：2026-06-02  
**范围**：Design 前置（constraints、常量、07 文档）  
**验收脚本**：[`titanium-agent/scripts/verify_step3.py`](../titanium-agent/scripts/verify_step3.py)

---

## 验收结论

**通过，可进入 Step4（Design Service + `/api/design`）。**

---

## 检查项

| # | 检查项 | 结果 | 说明 |
|---|--------|:----:|------|
| 1 | `inverse/element_constraints.json` 落盘 | ✅ | 14 元素 `[min, max]`（与 docs/09 验证模板一致，待旧项目校准时可替换） |
| 2 | `CVAE_ELEMENTS`（14） | ✅ | 与 checkpoint `meta["elements"]` 一致 |
| 3 | `PLATFORM_EXTRA_ELEMENTS`（8） | ✅ | W, H, Ni, Cu, B, Mn, Y, Zn |
| 4 | `load_cvae_constraints()` | ✅ | 从 `CVAE_CONSTRAINTS_PATH` 加载并校验 14 键 |
| 5 | `expand_composition_to_platform()` | ✅ | 14→22 元素，8 项补 0.0 |
| 6 | `DESIGN_VERIFY_PROCESS` | ✅ | config 默认 `as-received` |
| 7 | Design 验证相变温度常量 | ✅ | `DESIGN_VERIFY_TRANSITION_TEMPERATURE = 882.0` |
| 8 | CVAE 采样 5 组 | ✅ | `CompositionGenerator.sample_compositions` 正常 |
| 9 | `docs/07` 已更新 | ✅ | 14 元素、补 0、882.0、占位工艺 |
| 10 | `design_service` 未实现 | ✅ | 仍为 stub（Step4） |

---

## 交付物

| 文件 | 变更 |
|------|------|
| [`inverse/element_constraints.json`](../inverse/element_constraints.json) | 新增 |
| [`services/constants.py`](../titanium-agent/services/constants.py) | 常量 + `load_cvae_constraints` + `expand_composition_to_platform` |
| [`docs/07_模型输入规范.md`](./07_模型输入规范.md) | CVAE / 验证环节 / 常量引用 |
| [`scripts/verify_step3.py`](../titanium-agent/scripts/verify_step3.py) | Step3 验收脚本 |

---

## 复现

```bash
cd titanium-agent
.venv/bin/python scripts/verify_step3.py
```

---

## 下一步：Step4

- 实现 `services/design_service.py`（采样 5 组 → 补零 → `prediction_service` → 排序）
- `api/design.py` 去掉 501
- 可选 `ml/inverse/cvae_inference.py` 薄封装
