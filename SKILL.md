---
name: live2d-halfbody
description: 从一张立绘或一段角色描述，做出能在 VTube Studio 里直播用的半身 Live2D 皮套，不用手动建模、不开 Cubism Editor：图像模型出图、See-through 拆层、代码补细节和绑定、自查后装进 VTS。默认带分部件转头（左右约 25°）、歪头、脸颊 Q 弹、身体跟随、呼吸、眨眼和单眼眨眼、口型、四个表情、头发分段摆动（短发、过肩长发或双马尾，刘海可有可无，侧发可别在耳后）、挂件和耳坠摆动、眼镜、招手/摊手/指向三个手势和脸红。用于用户想新做一个皮套（有立绘、只有描述、或已有分层文件）、检查皮套素材、或调整已有角色的动作幅度时。Builds a half-body Live2D avatar for VTube Studio from one character illustration or a text description.
---

# 半身皮套：从一张立绘到 VTube Studio

给不想手动建模、不想调网格的人。一张立绘或一段角色描述进去，Agent 一步步做出能在 VTS 里直播用的半身 Live2D 皮套。用户只做三件事：

1. **确认立绘**（第 1 步）；
2. **同意把立绘传到 See-through**（第 3 步，Hugging Face，备用魔搭）；
3. **在 VTS 里看效果**，回复 `通过` 或 `不通过：<现象>`（第 5 步）。

其余由 Agent 完成，并在交给用户前自查。

## 跑一次就有的功能

| 功能 | 驱动 |
|---|---|
| 转头左右、上下（参数 ±30，满幅时左右约 25°，抬头约 17°，低头约 14°）：脸、五官、耳朵、刘海、侧发、后发、帽子、眼镜各自按头的立体转，远侧的眼眉变窄、耳朵滑到脸颊后面；歪头时身体跟着倾斜 | 摄像头 |
| 脸颊 Q 弹：转头、点头时下半边脸颊跟着晃一下再停住 | 物理 |
| 身体跟随：左右转、前后、呼吸起伏 | 摄像头、VTS 自动呼吸 |
| 眨眼、单眼眨眼（快闭上时换成画好的闭眼）；半闭眼时双眼皮淡出 | 摄像头（左右眼分开） |
| 眼珠跟随、眉毛上下 | 摄像头 |
| 张嘴说话：嘴沿脸的倾斜开合，微张时是原画的闭嘴；嘴形变宽变窄、u 和 o 时变圆，和张嘴一起组合出 a、i、u、e、o；嘴角笑 | 摄像头 |
| 头发分段摆动：刘海（可选）、两侧（三段，从发根到发梢一段跟一段；可别在耳后）、后发或发髻；点头时上下弹。双马尾每条从发绳往下单独摆，同样分三段。过肩长发在肩膀以下跟身体走 | 物理 |
| 挂件（项链吊坠、耳坠）摆动 | 物理 |
| 眼镜跟着脸转 | 摄像头 |
| 表情：笑眼 N1、O 型嘴 N2、急眼 N3、困扰 N4，清除 N0 | 快捷键 |
| 手势：招手 N5、摊手 N6、指向 N7 | 快捷键（也配了摄像头手势，见“已知问题”） |
| 脸红 N8 | 快捷键 |

做不到：侧脸（要侧脸素材）、全身、手臂跟着摄像头连续动（要分段手臂素材）。产出是 VTS 直接用的 `.moc3`，不是 Cubism Editor 的工程文件（`.cmo3`），Editor 打不开。精修级的效果（更细的物理、更多表情、商业级网格）要把 `layers-st/` 的图层导进 Cubism Editor 重新绑定。

## 文件夹

```
素材/角色名/                 立绘、提示词、变体、See-through 结果、图层
  A0-base.png                定稿立绘
  prompts/                   从 references/提示词/标准/ 复制，填好 [[…]]
  check/                     每张变体的对位检查图
  seethrough.psd             See-through 的原始结果
  seethrough/                拆成每层一张 PNG
  layers/                    自拆的图层：只作 See-through 合成的底，不单独交付
  layers-st/                 最终图层（See-through 合成，含手势和脸红）
  R0-rest.png                最终图层的静止合成，脸红变体的底图
  R0-rest-key.png            同一张合成放在纯色底上，手势变体的底图
角色/角色名/
  character.json             位置、幅度、图层对照
  标注.png                    character.json 里的位置画在立绘上
  filled/                    补过的图层：转头、头发甩开时会露出的地方（fills 写）
  素材检查/  prepared/  build/runtime/  自查/  vts/
```

## 步骤

命令都在用户的工作目录（放 `素材/`、`角色/` 的地方）里跑，命令前加 `PYTHONPATH=<skill 目录>`（如 `~/.claude/skills/live2d-halfbody`），Python 才找得到 `rigkit`。

### 0. 检查环境

```
python -m rigkit.doctor
```

有 ✗ 的先处理完再出图，否则会在出完二十来张图之后才卡住。! 只影响一部分：没有 See-through 令牌时匿名额度不一定够，没有 ffmpeg 时出不了自查短片，没有 Codex 时用其他图像工具出图（见第 2 步）。

### 1. 立绘 —— 用户确认

把 `references/提示词/标准/` 整个复制到 `素材/角色名/prompts/`，先填好 `A0-base.txt` 里的 `[[…]]`（外貌、刘海、两侧头发、头发长短、眼镜、耳坠）。

- 只有描述：照描述填，生成立绘。
- 有立绘：存为 `素材/角色名/参考.png`，生成时作为参考图附上，得到一张按绑定要求画的版本（脖子露出；有刘海时停在眉毛以上；两侧头发盖住耳朵到下巴为止，或别在耳后；平光、白底、手臂和身体之间留缝）。原图不满足这些要求时，直接拆会在动起来时出问题。

```
python -m rigkit.variants 素材/角色名 A0-base
```

没有 Codex 时按第 2 步的“用其他图像工具出图”出 A0。给用户看，用户确认后才往下做。

已有按 [图层清单](references/图层清单.md) 分好层的文件时，跳到第 4 步。

### 2. 出图

把 `prompts/` 里其余的 `[[…]]` 换成这个角色的描述；角色没有的部件删掉对应的提示词：帽子或发饰 V1，耳前的侧发 V2，刘海 V3，挂件 V9（S1 里同时删掉那一行，见 [出图](references/出图.md)）。然后：

```
python -m rigkit.variants 素材/角色名
```

依次生成 13～17 张“整张图改一处”的变体，每张出对位检查图。偏移 4 px 以内、改动只在该改的地方算合格；不合格删掉重出，同一张最多三次。细节见 [出图](references/出图.md)。

**用其他图像工具出图**（没有 Codex，或 Agent 自己能出图）：`variants` 遇到已经有的图只做检查，不重出，所以可以先用别的工具把图出好放进去。

```
python -m rigkit.variants 素材/角色名 --list
```

每行一张图：要附的图、提示词文件、出了没有。按顺序一次出一张，附的图标着“还没有”时等它出好：

- 提示词用 `prompts/<名>.txt` 的全文，不改写；只附列出的那一张图，让工具在它上面改。A0 附参考图，没有参考图时直接生成。
- 工具要能改图：给一张图和提示词，返回改过的同一张图。只能凭文字出新图的工具只能出 A0。
- 存为 `素材/角色名/<名>.png`，和附的图长宽比相同。不裁、不加边、不抠图、不修补。
- A0 出成正方形；不是 1254×1254 时缩放到这个尺寸（做过的角色都是这个尺寸）。

出完一批，跑一次 `python -m rigkit.variants 素材/角色名` 出检查图，合格标准同上。第 3 步的手势和脸红同样：`--list F1-blush P1-wave P2-explain P3-point`。还没用 Codex 以外的工具完整做过一个角色。

### 3. 拆层 —— 用户同意上传

先用变体自拆，作为合成的底：

```
python -m rigkit.split 素材/角色名 素材/角色名/layers --pad-top 90
```

再问用户是否同意把立绘传到 See-through，同意后：

```
python -m rigkit.seethrough fetch 素材/角色名/A0-base.png 素材/角色名/seethrough
python -m rigkit.seethrough split 素材/角色名 素材/角色名/layers 素材/角色名/layers-st --pad-top 90
```

`fetch` 先试 Hugging Face，没跑成再换魔搭（`--site hf` 或 `--site modelscope` 指定一个），各用能给的最高分辨率。也可以把网页版、ComfyUI 或自己显卡跑出的 PSD 交给它：`fetch 那个.psd 素材/角色名/seethrough`。本机装了 See-through 时用 `--site local`：不传图，不占额度（见“环境”）。

最终图层必须走 See-through：自拆的图层动起来边缘有碎点、被挡住的头发补不全，不单独交付。当天没有额度时，换另一个网站、等第二天，或者用 PSD。

闭眼、笑眼先用自拆的。看 `layers-st/拆层总览.png`，把闭眼、笑眼放大三到四倍：边缘毛躁、带进旁边的线（眼尾贴着脸的轮廓线时最常见）或有碎块时，再把这两张变体交给 See-through 拆（规则第 103 条），然后重跑 `split`：

```
python -m rigkit.seethrough fetch 素材/角色名/D5-eyes-closed.png 素材/角色名/seethrough-D5-eyes-closed
python -m rigkit.seethrough fetch 素材/角色名/D6-eyes-smile.png 素材/角色名/seethrough-D6-eyes-smile
```

传到网站同样先问用户，每张占一次额度。本机跑时加 `--site local --head-from 素材/角色名/seethrough`：只把头部裁出来放大到 1280 拆，约 9 分钟一张。`split` 看到这两个文件夹就用 See-through 的睫毛层，没有就用自拆的。

`split` 会逐条打印它对 See-through 图层做的修正（裁掉画到别处的、挪回归错的配饰、补漏画的部件），规则见 [规则](references/规则.md) 的“See-through 合成”。看 `layers-st/拆层总览.png`：每层只有自己的东西，静止合成和立绘只差在画风。两只耳朵是单独的图层（Ear_L/R，在脸下面）；嘴、鼻子、生气和为难的眉毛是自拆的，边缘做软；闭眼、笑眼用 See-through 拆时，双眼皮按原图调深浅和颜色。

然后做手势和脸红：

```
python -m rigkit.extras 素材/角色名 素材/角色名/layers-st        # 写出 R0-rest.png 和 R0-rest-key.png
python -m rigkit.variants 素材/角色名 F1-blush P1-wave P2-explain P3-point
python -m rigkit.extras 素材/角色名 素材/角色名/layers-st        # 加进图层
```

看 `layers-st/手势和脸红.png`：每行是静止、变体、模型里打开后的样子，手臂和身体接得上、手的边缘干净才往下做。

### 4. 生成并自查

```
python -m rigkit.estimate 素材/角色名/layers-st 角色/角色名 --name 名字
python -m rigkit.check_art 角色/角色名/character.json
python -m rigkit.fills 角色/角色名/character.json
python -m rigkit.prepare 角色/角色名/character.json
python -m rigkit.build 角色/角色名/character.json             # 几分钟
```

- `build` 发现图层或 `character.json` 比上次 `prepare` 新时，会先自己 `prepare`。

- `estimate` 不覆盖已有的 `character.json`，写成 `character.draft.json`；图层改过要重估时，比对后换上。
- `fills` 把图层复制到 `角色/角色名/filled/`，补上转头、头发甩开时会露出的地方（帽子两侧压到侧发后面、后发里颜色不对和有洞的地方、闭眼笑眼里的碎块），正面不变；`character.json` 的 `art` 改指向它，原来的图层文件夹记在 `art_drawn`。图层改过后从 fills 重跑。
- `标注.png`：脸的椭圆、眼眉鼻嘴、歪头转轴、颈根、肩、腰、发根线不在对的位置时，改 `character.json` 里对应的数字，重新 prepare 和 build。
- `素材检查/`：`露底` 有品红、`原画对照` 有成线的红色时，回到第 3 步。`透出背景` 列出静止时没盖住的地方、手势时变透明的地方，再看 `青底.png`（静止和各手势放在青色背景上）：白衣服、浅色皮肤处的缺口在白底上看不出。手臂挪开处变透明是正常的，其余回到第 3 步。

自查：

```
python -m rigkit.rigcheck 角色/角色名/character.json
python -m rigkit.preview flips 角色/角色名/build/runtime
python -m rigkit.preview sheet 角色/角色名/character.json 角色/角色名/自查 新版=角色/角色名/build/runtime
python -m rigkit.preview clip 角色/角色名/character.json 角色/角色名/自查/动作.mp4 新版=角色/角色名/build/runtime
```

`rigcheck` 比模型和绑定本身在 19 个姿势（转头、脸颊摆到底、半闭眼、闭眼、笑眼、张嘴和嘴形）上是否一致：每个姿势“差 >40 的像素”应为 0，不为 0 时看 `自查/模型和绑定.png` 里那一行（模型 | 绑定 | 差值）。翻折三角形应为 0。看放大图和短片里的固定检查区（眉毛和刘海、脸边、下巴和脖子、太阳穴和耳朵、眼角和睫毛、嘴角），有问题先修，再交给用户。同姿并排比较时，左侧放用户认可的基线。

**颈侧与眼角必查。** 见[颈部与接缝](references/颈部与接缝.md)。检查耳后遮挡、斜抬歪头时两侧轮廓、躯干整体跟随、半睁笑眼与单眨。标准分层模型运行下方检查。先看标记处，再看恢复头发后的连续动作。异常角色才单独标定可选的 `neck.overlap`。

```sh
python -m rigkit.neckcheck 角色/角色名/build/runtime/Model.model3.json --out 角色/角色名/自查/颈部
```

再在 VTS 的背景色上，把闭眼、半闭、笑眼、张大嘴、半张嘴、三个手势、左右甩头各渲一张，眼睛、嘴、头发交界放大三到四倍看：用户在 VTS 里最先看到的就是这些画面。

### 5. 装进 VTS —— 用户验收

```
python -m rigkit.vts 角色/角色名/character.json --install
```

新模型可以在 VTS 开着时装；覆盖已装的模型要先退出 VTS，这时保留用户在 VTS 里调过的设置，只补缺的快捷键和映射。VTS 开着又要换新版时，改 `vts.name` 和 `vts.folder` 装成新文件夹。

给用户并排图、短片和下面这张清单，回复 `通过` 或 `不通过：<现象>`：

| 看什么 | 怎么做 |
|---|---|
| 转头、歪头 | 左右上下转头、歪头：脸、头发、帽子、耳朵跟着转，没有裂缝、碎点、留在原地的东西 |
| 脸颊 | 转头、点头：下半边脸颊晃一下再停住，脸的轮廓保持圆滑，下巴边不露背景 |
| 眼睛 | 眨眼、单眼眨眼、半闭眼；转头时睫毛不穿过头发 |
| 嘴 | 说话、笑；说 a、i 时嘴不比笑到最大还宽，说 u、o 时嘴变圆；闭着嘴转头时不歪嘴 |
| 头发 | 甩头：刘海、侧发、后发分段摆，从发根到发梢一段比一段晚；点头时上下弹；长发在肩膀以下跟身体 |
| 挂件 | 身体动时吊坠摆动，底下的衣服完整 |
| 身体 | 身体跟随左右转、前后，呼吸起伏 |
| 表情 | N1～N4 切换，N0 清除 |
| 手势 | N5～N7：身体画风不跳，手的边缘干净；手势打开时转头，手臂跟着身体走 |
| 脸红 | N8：边缘柔和；甩头时头发下面不露边 |

用户说嘴一直张得很大、u 和 o 不变圆、i 不变宽时，按用户的摄像头校准（第 147 条）：
- 在 VTS 的参数面板看用户闭嘴、说 o、说 i 时的 MouthSmile 读数，把 MouthSmile → ParamMouthForm 的输入范围设成从 o 的读数略高处到 i 的读数略低处，闭嘴落在中间。
- 平常说话张嘴读数就常到顶时，调小 `character.json` 的 `mouth.open_max`（例如 0.7），重新 build。

## 调幅度

动作幅度都在 `character.json`：

| 想改 | 字段 |
|---|---|
| 歪头角度 | `head.tilt_deg`（满幅时的度数） |
| 转头幅度 | `turn.level`：`OB`（默认，左右约 25°）、`OA`（约 15°） |
| 身体倾斜 | `body.tilt_deg`（每单位参数的度数，满幅 ×10） |
| 呼吸起伏 | `body.breath.head`、`body.breath.shoulder`（像素） |
| 身体跟随 | `body.turn`、`body.shift`、`body.lean_y` |
| 头发摆幅 | `hair.locks.<图层>.swing`；中段和发梢 `hair.locks.<图层>.bend`；点头 `hair.locks.<图层>.pitch` |
| 物理手感 | `hair.locks.<图层>.chain`（三段）或 `physics`：`delay` 越小越拖、`length` 越长越慢 |
| 挂件摆幅 | `dangles.<图层>.deg`（满幅时的度数） |
| 半闭眼 | `eyes.crease_fade`（双眼皮淡出的区间）、`eyes.lower_from`（下眼睑开始合的位置） |
| 嘴从哪里开始张 | `mouth.open_from`：摄像头读数低于它时保持闭嘴 |

幅度按 VTS 半身取景和真人动作判断：正常歪头约 15°，模型只转 3° 就等于没有。改完重新 build。其余字段见 [配置说明](references/配置说明.md)。

## 改 rigkit 之后：回归

改了 rigkit 的代码，先在已有的角色上比新旧两版，再交付（规则第 99、145 条）：

```
python -m rigkit.regress layers 回归/日期 素材/角色A 素材/角色B ...           # 图层：每个角色几十秒
python -m rigkit.regress rig 回归/日期 角色/角色A/character.json ...           # 绑定：不构建，每个角色一两分钟
```

旧版默认是这个 skill 的上一次提交（`--old` 可以换成别的 git 版本，或一个含 `rigkit/` 的文件夹）。See-through 的结果用素材文件夹里已有的，不重跑。打印每个角色哪些图层、哪些姿势变了，只给变了的地方出“旧｜新｜差异”的放大图（`回归/日期/对比/`）。

- 所有角色都跑：哪些角色受影响由比出来的数字定，不靠猜。
- 只看变了的地方：变化都在预期的位置才收；没变的角色不用看图。
- 只给要交付的角色构建模型、装进 VTS。

## 规则

全部规则和来由见 [规则](references/规则.md)。最常被违反的几条：

- 动手前先查 Live2D 的标准做法，说清楚打算怎么做。
- 切图用 See-through，图像模型只补它给不了的细节（表情、被挡住的部分、手势）。
- 只处理有把握的部分：See-through 的图层整块用，代码只做整块的取舍、挪动和按不相连的块分开，不在它的层里按颜色逐像素再切（切出来都毛躁）。要改一处，先和 See-through 原样并排放大比，没有明显更好就不改。
- 新规则先在所有已有角色上量判断依据、定适用范围，改完用 `rigkit.regress` 在所有角色上比新旧两版，不误伤已通过的角色。每条规则写明范围：通用，还是只在某种情况下触发（触发条件、不管哪些情况）。
- 每轮给同尺寸并排图和短片，由人判断；翻折数、像素差只用来排查破面。
- 同一个症状修了三轮还在，停止改代码，改用素材解决。
- 图像模型只派“整张图改一处”，不派“只留一部分”；要的部分由代码用差值算。
- 传图到外部服务前先问用户；账号和 token 由用户自己注册、自己填，不在对话里复述 token。
- 安装时不覆盖用户的 vtube.json，覆盖已装模型时 VTS 要先退出。

## 环境

- **Python 3.10+**：`pip install -r <skill 目录>/requirements.txt`（系统 Python 不让装时建一个虚拟环境）。出短片要 ffmpeg。
- **Codex 命令行**（出图）：ChatGPT 桌面版自带，或单独安装的 `codex`（在 PATH 里即可），登录 ChatGPT 账号；都不是时把环境变量 `CODEX` 指向它。没有 Codex 时用其他能改图的图像工具，见第 2 步。
- **See-through**（拆层），两个网站跑的是同一个模型，至少准备一个：
  - **Hugging Face**（首选，几分钟一次，最高 1280）：不登录时每天的免费显卡时间不一定够跑一次；用户注册免费账号、建一个 Read token，放进环境变量 `HF_TOKEN` 或 `~/.cache/huggingface/token`（`hf auth login` 存的位置），每天约 1～2 次。
  - **魔搭 ModelScope**（备用，免费，最高 1536）：用户注册账号、建一个访问令牌，放进环境变量 `MODELSCOPE_API_TOKEN` 或 `~/.cache/modelscope/token`。要排队，一次可能半小时。1536 的头发轮廓和眼睛比 1280 更接近原画。
  - **本机**（可选，不传图，不限次数）：在 Apple 芯片、24 GB 内存上验证过，1280 整张约 21 分钟，只拆头部约 9 分钟；第一次运行下载约 13 GB 模型。装好后把环境变量 `SEETHROUGH_DIR` 指向它，装法见 [出图](references/出图.md) 的“本机跑 See-through”。
- **VTube Studio**（Steam 版）。
- **Live2D Cubism Core**（预览、自查、图标要用）：装了 Cubism Editor 时自动找到；否则下载 Cubism SDK for Native，把环境变量 `CUBISM_CORE` 指向其中的 Core 动态库。Core 按 Live2D 的许可使用，不随本 skill 分发。

macOS 上验证过；Windows 未验证。

## 已知问题

- 摄像头手势（张开手掌 = 招手、双手张开 = 摊手、竖食指 = 指向）：第一个角色能触发，第二个角色配置逐字段相同却不触发，原因未查明。快捷键 N5～N7 不受影响。
- 静止时是 See-through 画的样子，比原画软一点，睫毛、发梢描边的细节少一些。
- 戴眼镜、镜框紧挨双眼皮时，See-through 会丢掉双眼皮线，在睫毛上沿画一道浅灰带，按原样保留。
- 自拆的闭眼、笑眼可能带进旁边的线（眼尾贴着脸边轮廓线时，转头在脸边露出一小段），边缘也可能毛躁；四个测试角色的自拆版都有这个问题，最后都交给 See-through 拆了。
- 侧发甩开、转头时露出的是后发本身，颜色比侧发深一点，当作头发的暗面。
- 第 4 步直接用自己分好的图层时，被挡住的部分要按 [图层清单](references/图层清单.md) 画完整（刘海下面的头顶和额头、耳朵后面）：转头左右约 25°，没画到的地方会露出背景。第一个测试角色的旧图层（See-through 之前手工修的）在新转头下露背景，两档都有，要用现在的流程重做。
- 长侧发甩动时，个别角色的侧发拟合不进网格，会整层按关键形写进模型：动作不变，模型文件变大（corn 约 88 MB，其他角色约 37 MB）。
- 闭眼换图那一瞬间（睁开 0.13～0.14）两层各半透明，叠出一层浅灰影，眨眼时一闪而过。
- 帽子上垂下的丝带要分段摆时，丝带层（`Hat_Ribbon`）要手工从帽子层切出来，skill 不会自动切（规则第 144 条）。
