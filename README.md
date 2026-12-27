# 复杂光照条件下的人脸检测系统（改进版）

> 重庆大学计算机视觉课程实践（选题四：复杂光照条件下的人脸检测系统设计与实现）  
> 小组成员：穆柳青、谈佳

## 在线演示（扫码即用，浏览器本地推理）

- **在线体验地址**：https://tjia66272-hub.github.io/CV/
- 所有图片与检测计算均基于 **OpenCV.js 4.10.0** 在当前浏览器 WebAssembly 沙盒内本地运行，照片**不上传至任何服务器**；系统**仅定位人脸位置，不做身份识别**。

## 核心改进内容

在保留原答辩系统界面与基线（YuNet、Haar、Gamma、CLAHE、单尺度 Retinex）的基础上，基于官方 **WIDER FACE `WIDER_train`**（严格分层划分为 800 张训练 / 200 张验证，与 214 张 `WIDER_val` 留出测试集完全图像互斥、零数据泄露）完成了四项升级：

1. **自训练 Zero-DCE++ 轻量化低照度增强网络**（7 层深度可分离 CNN，5,794 参数，27.6 KB ONNX）：20 轮无参考联合损失训练，验证集暗图归一化亮度由 `0.282` 提升至 `0.558`，在 WIDER_val 复杂光照测试集上取得 `98.54%` 最高精确率（仅 3 个误检）。
2. **自训练 5 类光照路由器 MLP**（16 维光度学特征 → 正常/低照度/逆光/局部强光/光照不均，1,157 参数，38.5 KB JSON）：验证准确率 `87.50%`，宏平均 F1 `87.48%`。
3. **自训练 48×48 难负样本人脸重打分 CNN**（79,281 参数，311.5 KB ONNX）：从 15,557 个真实 CLAHE/Zero-DCE++ 误检难负块中挖掘训练，验证 ROC-AUC `0.8724`、PR-AUC `0.8906`。
4. **IAF-YuNet 光照感知自适应融合与选择性残差 CNN 校验** + **ResNet10-SSD** 第三类经典 CNN 基线对照：
   - 原图锚点保底：彻底解决单尺度 Retinex 在局部强光场景下检出崩溃问题（稳保 `0.846` 置信度）；
   - 选择性 CNN 校验：在足球场复杂案例中将 CLAHE 新增的 2 个误检框清零（`2 → 0`）；
   - 路由器场景门控：正常与强光图跳过 Zero-DCE++ 分支，CPU 推理提速约 `38%`；
   - `WIDER_val` 留出测试集（IoU ≥ 0.50）：正常组 `AP@0.50 = 72.24% / F1 = 72.65%` 超越原图基线（`71.66% / 71.74%`），`YuNet-WBF` 在复杂组将召回率由 `78.02%` 提升至 `82.05%`（`+4.03 pp`）。

## 仓库结构

- `docs/`：GitHub Pages 静态网页演示系统（`index.html`、`style.css`、`app.js`、`worker.js`、`iaf_fusion.json` 及自训练轻量权重与对比视频）。
- `src/`：本机离线 Python 推理与演示后端（`iaf_core.py`、`lighting_demo.py`、`web_server.py`、`requirements.txt`）。

## GitHub Pages 启用说明

1. 打开仓库 **Settings → Pages → Build and deployment**；
2. Source 选择 **Deploy from a branch**，Branch 选择 **`main`**，目录选择 **`/docs`**，点击 **Save**；
3. 将本机 `待上传到GitHub_docs/` 中的 4 个自训练权重与视频文件（`zero_dce_wider.onnx`、`face_rescorer_cnn.onnx`、`illum_router.json`、`video_export_iaf.mp4`）上传至 `docs/` 目录后，等待约 1 分钟即可访问 https://tjia66272-hub.github.io/CV/ 完整体验全部改进功能。

## 本地运行（支持上传自选视频逐帧处理）

```bash
pip install -r src/requirements.txt
python src/web_server.py
```
