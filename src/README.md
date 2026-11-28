# 代码快照（只留能说明方法的脚本）

这些是**说明方法用的快照**，不是完整可运行的制作目录。完整制作目录（含依赖的 `src2/`、job 文件、光子图、帧）在夸克备份和盒子上。脚本里有硬编码路径 `/workspace/films/ARI-11_free_2min`，在别处用要替换。

| 路径 | 作用 |
|---|---|
| `photon_renderers/pool.py` | S4–S6 泳池：OceanFFT 水面、精确菲涅尔折射、12 档光谱色散、体积光、斯涅尔窗、瓷砖泳道 |
| `photon_renderers/oceanfft.py` | 海面高度场（FFT） |
| `photon_renderers/shot1.py` | S1：世界坐标锚定的单条折叠焦散 + Airy 亮侧尾 |
| `photon_renderers/jewel.py` | S7/S8：铸玻璃块光子图投影到墙面，带色光柱 |
| `photon_renderers/s8_build_fine.py` | S8 深推镜头的多级细光子图（重要性采样，四级 100/50/20/6 µm） |
| `photon_renderers/cup_photons.py`、`ripple.py` | 瓷碗内的光子焦散图（精确菲涅尔，釉 n=1.50、茶 n=1.333，含全内反射）；碗内涟漪高度场 |
| `blender_porcelain/b_porc.py` + `finS2_job_example.json` | Blender 4.5 Cycles OptiX 瓷碗场景与 job 文件示例（光子图间接光 + Cycles 直射，关 Cycles 焦散） |
| `assembly_qa/assemble.py` | 合成 720 帧、调光、叠化、标题 |
| `assembly_qa/qa_final.py` | 缺帧 / 黑帧 / 尺寸 / NaN / 跳变检查 |
| `assembly_qa/make_preview.sh` | 24 fps H.264 + 配乐 → 预览 MP4 |

方法与参数见 [`../docs/03-technical-specs-and-pipeline.md`](../docs/03-technical-specs-and-pipeline.md)。
