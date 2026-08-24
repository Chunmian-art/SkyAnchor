# SkyAnchor 代码结构梳理

SkyAnchor 是面向锚点引导流式分割的研究代码，核心方向是航拍数据适配、训练期
Token Router，以及通过周期性 VLM 重推理来刷新 SAM2 条件锚点。

## 主要入口

- `tools/inference.py`：离线图片/视频推理，最终从 `model.seg` 取得 mask。
- `run_streaming.py`：当前流式推理主入口，负责重锚定、SAM2 传播、部分缓存
  清理和视频输出。
- `skyanchor/train/train.py`：训练入口，组装模型、LoRA、数据集和 Trainer。
- `merge_checkpoint.py`：合并 LoRA、非 LoRA 参数及基础模型。
- `eval/eval_dronevideo.py`：DroneVideo Level2 分割评测。
- `eval/eval_dronevideo_level1.py`：DroneVideo Level1 属性问答评测。
- `eval/eval_skyfind.py`：SkyFind 评测。

## 核心模块

- `skyanchor/model/qwen2_5_vl.py`：Qwen2.5-VL 与 SAM2 的连接点，包含
  `<|seg|>` hidden state 投影、分割损失和 Router 接入。
- `skyanchor/model/token_router.py`：对每个 2×2 token block 学习权重并合并；
  当前正式代码只在训练时启用。
- `skyanchor/dataset/`：混合数据集、collator、视觉与 mask 预处理。
- `skyanchor/dataset/sub_classes/segmentation.py`：DroneVideo 以及其他分割
  数据集适配。
- `skyanchor/streaming/`：视频源、帧预处理、状态管理和输出组件。
- `skyanchor/train/custom_trainer.py`：参数分组、分组采样、checkpoint 保存。
- `sam2/`：经过本项目修改的 vendored SAM2，不能用 pip 安装版直接替换。

## 训练链路

```text
训练脚本
→ skyanchor/train/train.py
→ HybridDataset / 各数据集 adapter
→ processor + HybridDataCollator
→ Qwen2.5-VL 视觉与文本编码
→ 训练期 TokenRouter（可选）
→ <|seg|> hidden state → SAM2
→ LLM loss + segmentation loss + router auxiliary loss
→ CustomTrainer 保存 checkpoint
```

## 流式链路

```text
首帧 VLM 推理 → 初始 mask/seg token → 注入 SAM2 条件帧
→ 逐帧提取特征并传播 mask
→ 每 N 帧重新调用 VLM → 注入新条件锚点
→ 清理旧 feature 和 non-condition 输出
→ 可视化并写出视频
```

注意：当前实现没有严格做到常数内存。输入图像缓存和永久 condition anchor
仍可能随时长增长；公开说明中不应写成“理论无限长视频、固定显存”。

## 命名与协议策略

- Python 包名和内部 import 已改为 `skyanchor`。
- 展示名、CLI 标题和窗口名改为 SkyAnchor。
- `pixel_qwen2_5_vl`、`PixelQwen2_5_VL*`、特殊 token 和参数 key 保留，
  因为它们属于现有 checkpoint 协议，直接改名会导致权重迁移问题。

## 本次公开子集排除内容

未复制 checkpoint、数据集、视频、日志、结果目录、消融实验、论文草稿、
嵌套 `streaming-vlm` 仓库、私网 hostfile、个人 conda/绝对路径脚本和本地
批量 demo 配置。新目录不继承原仓库 `.git` 历史。
