# 《焦散 CAUSTIC》（ARI-11）· 制作思路与规范

> 公开仓库：制作思路与规范；帧与成片不在仓库内。**这里只放「想法、审美、设计语言、规范」和少量关键静帧**，不放渲染帧、EXR、视频、音频。
> 完整素材存放在私有网盘（链接不公开），工作副本在制作机上，详见 [`docs/07-where-things-live.md`](docs/07-where-things-live.md)。
> 这个仓库是 2026-11-28 由旧仓库精简重建的。旧仓库（含完整过程文件）已改名为 `caustic-film-old-archive`，说明见同一份文档。

**30 秒纯代码短片 · 720 帧 · 24 fps · 4:3 · 1440×1080。质量门槛：每镜头诚实评分 ≥ 9/10。**

一句话：焦散是走了不同路的光在同一处相遇；没有相遇的地方只是灰。水看不见，只能从它弯曲的光里看见。

## 读什么

| 文件 | 内容 |
|---|---|
| [`AGENTS.md`](AGENTS.md) | 接手入口：红线、规格、状态，先读这个 |
| [`docs/01-core-idea-and-story.md`](docs/01-core-idea-and-story.md) | 核心观点、叙事弧线、克制规则、10 镜分镜（帧精确） |
| [`docs/02-aesthetic-and-design-language.md`](docs/02-aesthetic-and-design-language.md) | 光、焦散、色散、色彩、材质、节奏、画幅 |
| [`docs/03-technical-specs-and-pipeline.md`](docs/03-technical-specs-and-pipeline.md) | 管线、各镜头渲染设置、组装调光、续渲 |
| [`docs/04-quality-bar-and-qa.md`](docs/04-quality-bar-and-qa.md) | 评分标准、QA 规则、自动报警 |
| [`docs/05-lessons-learned.md`](docs/05-lessons-learned.md) | 踩过的坑和被批评过的地方（包括「抄 Rez」那次） |
| [`docs/06-concept-evolution.md`](docs/06-concept-evolution.md) | v1 → v6 概念怎么变的、为什么变 |
| [`docs/07-where-things-live.md`](docs/07-where-things-live.md) | 帧、成片、完整备份在哪里 |
| [`docs/08-audio-direction.md`](docs/08-audio-direction.md) | 「声音从画面里长出来」的配乐思路与规格 |
| [`stills/`](stills/README.md) | 14 张关键静帧 + 全片联系表（JPG，总计约 3 MB） |
| [`src/`](src/README.md) | 能说明方法的小脚本（光子焦散、Blender 瓷碗、组装、QA） |
| [`audio_spec/events_locked.csv`](audio_spec/events_locked.csv) | 画面时间码点位表（64 个事件，帧号权威） |

## 状态快照（2026-11-28 12:40，Asia/Shanghai）

- **全片 720 帧已全部渲完并拼好**（1440×1080、24 fps、30.00 s，配乐为 v3 锁定母带）。泳池 S4–S6 全尺寸（RES=1.0）；S8（f0615–f0644）用四级细光子图在 coop 上重渲，12:28 完成。
- QA 通过：720/720 帧、无缺帧/黑帧/损坏帧；唯一的重复帧 f0644 = f0000 是设计（S8 溶回 S1）；接缝无闪烁。
- 诚实评分：只有 S2 稳定过 9；S3、S10 约 8.5–9；S1、S7、S8、S9 约 8.5；S4–S6 约 8（水面折射镜头偏泥、池壁/地砖重复）。**全片整体约 8.3–8.5，还没有达到 9 分线。**
- S8 弱点：开头的彩色宝石墙偏「彩灯」，624–628 亮度上冲略猛。
- 成片、预览、帧、评分表在夸克 `焦散CAUSTIC_ARI11_大文件_20261127/v5_当前版_20261128/ARI11_最终成片_20261128_S8精细版/`，以及 coop 的 `E:\ARI11_caustic\deliver`。
- 这是快照，实时状态以夸克里的评分表与接手代理的汇报为准。
