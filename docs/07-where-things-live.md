# 07 · 东西在哪

这个 GitHub 仓库**只放想法、审美、规范和少量静帧**。所有帧、EXR、成片、配乐、旧版本都在下面这几处。

## 1. 夸克网盘（完整备份，私密分享）
- 分享链接：<REDACTED>　提取码：**REDACTED**
- 文件夹名：**「焦散CAUSTIC_ARI11_大文件_20261127」**
- 内容（保持制作目录的相对路径）：

| 路径 | 内容 |
|---|---|
| `CONCEPT*.md`、`PROGRESS.md`、`REVIEW_ted.md`、`docs/` | 全部概念文稿、完整过程日志、评审全文、渲染/续渲/Mark1 队列文档 |
| `v5/src/`、`src/`、`src2/` | 当前生产代码、已搁置的 v1/v2 代码和可复用后期 |
| `v5/m1final/` | Mark1 最终 EXR（S2/S3/S9/S10，255 张） |
| `v5/ripmaps3/` | S3/S9 涟漪光子图（续渲 S3 必需） |
| `v5/frames_final/` | Box 最终 PNG：S1、S7、S8 及日志；泳池半尺寸旧帧 |
| `v5/frames_pool1440/` | 泳池 1440×1080 重渲帧（以夸克实时列表为准，新帧的同步由渲染接手代理负责） |
| `v5/assembly/` | 组装好的 720 帧、QA 报告、预览 MP4 |
| `v5/samples/`、`v5/sxs/`、`samples/`、`samples2/` | 样张、对比图 |
| `audio_zuie/` | 醉鹅配乐：v3 锁定母带、分轨、cue sheet、核验报告、v1/v2 |
| `audio_picture/` | 点位表、混音器、采样库 |
| `mark1_snapshot/` | 2026-11-27 从 Mark1 拷来的脚本与日志 |
| `ref/` | 第三方参考（仅内部学习，不要再分发） |
| `github_repo_only_20261128/` | 旧 GitHub 仓库里独有的 33 个文件（交接文档、coop 脚本、S8 脚本等）+ 旧仓库 git 历史 bundle + 备份清单 |

## 2. coop（用户的电脑，Windows 11）
- 目录 **`E:\ARI11_caustic`**：独立 Python 3.13 + venv、`src2`、`v5`、`ref`、`frames_pool1440`、日志、`launch_disp.ps1` 等。
- Mark1 已永久下线，之后所有渲染都在 coop 上做（PowerShell；没有 `||`）。
- 渲染接手代理会把整理好的素材拷到这里；这里是制作的工作副本。

## 3. 盒子（沙盒）
- 制作目录 `/workspace/films/ARI-11_free_2min`（脚本里的硬编码根路径）。盒子会不定期被替换，**不要把唯一副本留在盒子上**。

## 4. GitHub
- **本仓库** `QiudaoyuyuLV/caustic-film`（私有）：精简后的想法与规范，2026-11-28 重建。
- `QiudaoyuyuLV/caustic-film-old-archive`（私有）：重建前的旧仓库，整体改名保留，内含 Git LFS 大文件约 3.8 GB（成片预览 MP4、全部帧、EXR 等，**都已在夸克备份**）。保留它是因为当前令牌没有删库权限；删除后 LFS 额度才会释放。是否删除由用户决定。
- 渲染帧和成片**不再放 GitHub**（免费额度 LFS 10 GiB 存储 + 10 GiB/月带宽，两部片子共用），只放夸克。
- 创作规范仓库：`QiudaoyuyuLV/ximinsi-creative-spec`。

## 5. 当前应该使用的关键文件
| 东西 | 位置 |
|---|---|
| 点位表（画面时间码权威） | 本仓库 `audio_spec/events_locked.csv` |
| 配乐母带 | 夸克 `audio_zuie/CAUSTIC_score_v3_locked.wav` |
| 最新预览 | 夸克 `v5/assembly/ARI11_CAUSTIC_preview_score_v3.mp4`、`…picture_lock_silent.mp4` |
| 当前概念 | 本仓库 `docs/01-core-idea-and-story.md`（v6 r3）；旧文稿在夸克 |
