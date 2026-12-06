# PORTING.md：把一个任务移植到 rdskills（真机轨道 V1R）

给移植 agent 的规程。库的负责人是 acct1 的 `skills` 会话（下文“库负责人”）；它看不到你的对话，只看这里说的文件。
先读：本文件 → `README.md`（规则、结构、怎么跑）→ `rdskills/scripts/pickup.py`（最短的完整脚本）→ `rdskills/skills.py` 里各技能的 docstring。
规则不重复写，见 README 开头和 `/root/AGENTS_KT4.md`：只用 RGB + 关节 + 指令 + 标定 + 通用模型；不用网格/资产/真值/配置事实；动作按指令写的做（推就推、扫就扫、交接就交接）。

## 1. 脚本放哪、怎么注册
- 一个任务一个文件：`rdskills/scripts/<task>.py`。只属于它的辅助代码放 `rdskills/scripts/_<task>*.py`（下划线开头的模块不会被当成脚本）。
  例外：库负责人的三个脚本按技能命名，一个脚本可以服务多个任务：`pickup.py`（general_pickup）、`push.py`（push_T）、`stack.py`（stack_bowls）；
  `tools/check_script.py general_pickup` 会自动对到 `pickup`。移植任务一律用任务名。
- 脚本是一个生成器函数，用指令文字的正则注册；包里的模块会被自动导入，**不用改 `scripts/__init__.py`**：
  ```python
  from .. import skills as S
  from ..ground import phrase_prompts, script

  @script(r"pick up the (?P<desc>.+?) by (?P<cm>\d+(?:\.\d+)?) ?cm")      # 匹配 obs["instruction"]，命名组作为参数传进来
  def pick_up(ctx, desc, cm):
      yield from S.observe_pose(ctx)                                        # 每个技能都用 yield from 调；每 yield 一次 = 一个控制步
      found = yield from S.see(ctx, phrase_prompts(desc), consensus=True)
      ...
      yield from S.hold(ctx)                                                # 做完就原地保持（或先 S.go_home）
  ```
- 正则只许命中你这个任务的指令（42 条指令在 `tests/instructions.json`）。选脚本只看指令文字；代码里不许出现任务名、模式名（文件名和 docstring 除外）。
- 标准和 random 模式是同一个脚本、同一份代码；区别只能来自观测。

## 2. 你能建、能改的文件（都在 /root/robodojo/skills 下）
| 可以 | 不可以 |
|---|---|
| `rdskills/scripts/<task>.py`、`rdskills/scripts/_<task>*.py` | `rdskills/` 里别的任何文件（共享模块、别人的脚本、`scripts/__init__.py`） |
| `tasks_dev/<task>/`（笔记、STATUS、自己的小工具、布局清单） | `adapter/`、`tools/`、`tests/`、`README.md`、`STATUS.md`、`HANDOVER.md`、`PORTING.md`、`CHANGELOG.md` |
| `requests/<task>.md`（§3） | 别人的 `requests/`、`tasks_dev/`、`versions/` |
| `logs/<task>_*`、`outputs/inproc/<task>_*`、`outputs/views/<task>/`（工具自己写） | `/root/robodojo/tasks/*` 旧目录、`RoboDojo`、`shared/`（只读，可以看旧 README 里的任务事实和失败经验） |
| `versions/<task>_V1R/`（只通过 `tools/freeze.sh` 建）、tasks.json 里自己的 `<task>@skills` 条目（只通过 `tools/register.py`） | 手改 tasks.json、手改 `versions/` 里的文件 |

**旧代码：复制，不 import（用户 2026-11-10 规定：真机轨道的代码要开源，必须能单独拿出去）。**
旧网格专家的代码（`/root/robodojo/tasks/*`、`shared/robodojo_rl`、`ablation/` 等）可以用，也鼓励用，但只能**把需要的那段复制**进你的 `_<task>*.py`
（通用的部分提 request，由库负责人并进 rdskills），在副本上改：
- 不许 `import robodojo_rl / number / expert / percept …`，也不许 import rdskills、标准库白名单和 numpy / torch / cv2 / scipy 之外的任何东西；
- 不许动 `sys.path`（`sys.modules`、`PYTHONPATH`、`importlib`、`__import__` 同理）；
- 代码里不许有写死的 `/root/…`、`/mnt/…` 之类机器路径。路径只从 `calib` / `seg` / `depth` 里可用环境变量覆盖的默认值来；需要新路径就提 request；
- 复制不改变真机规则：副本里和网格、资产、真值、任务配置有关的部分要删掉或换成观测；
- 来源只用中性措辞写一句（例如 `adapted from an earlier mesh-based expert`），不写机器路径和内部目录名。
`tools/check_script.py <task>` 会查前三条（`--all` 查全部脚本），不过不能写 `ready_for_audit`。开源前的整体清单见 `RELEASE.md`。

所有 agent 的开发作业都 import 同一份工作副本。共享模块由库负责人改，保持旧调用方式可用，每次改动记在 `CHANGELOG.md`（只增不改）；出了问题先看它。

> **留出评测每个进程只跑一批（`--batches 1`，用 `--first` 往后挪）**：第二批起静态 Geometry 物体（试管架之类）的碰撞体还停在第一批的位置
> （acct2-insert_tubes 实测同一份代码第一批 10/10、第二批 0/9），而且显存随每次重置增长（第四批曾爆显存）。没有静态几何体的任务跑两批目前没见出错，但数字有疑问时先按一批重跑。

## 3. 需要新技能，或要改共享模块
1. 写进 `requests/<task>.md`（一个任务一个文件，多个需求就多个小节）：
   ```
   ## R1 <一句话标题>
   状态: open
   要什么: ...（建议的函数名和参数；或者共享模块里哪一行有什么问题）
   为什么: ...（哪条指令、哪一步需要；别的任务会不会也用到）
   证据: ...（留出布局上的现象、日志路径、数字）
   现在的临时做法: rdskills/scripts/_<task>_xxx.py 里的 yyy（如果有）
   ```
2. 同时在 `/root/robodojo/REPORTS.log` 写一行 `need_skill`（格式见 ACCOUNT2.md §6）。
3. 不要等：先把需要的代码写在自己的 `_<task>*.py` 里继续做。库负责人会定期看 `requests/`，回复写在 **`requests/<task>.reply.md`**
   （单独的文件，2026-11-10 20:05 起：你整篇重写自己的申请文件时不会把回复冲掉；请每次动手前看一眼它和 `CHANGELOG.md`）。
   回复里每条会是：`已有（用法）`（库里已经有或刚加了，请改用库的）、`接受`（等你验证后合并）、`question（要你补什么）` 或 `declined（原因、改用什么）`。
   合并规则：**你的留出仿真结果确认临时版能用之后**，把该条“状态”改成 `validated`（写上留出成功率和日志路径），库负责人把它并进共享模块
   （保留你的函数名，你只改 import）；纯感知函数离线精度数字够了可以写 `ready_to_merge`；几个任务写了同一件事时，先 validated 的实现为准。
4. 库里**现在没有**、多半要申请的：插入和腕部伺服对准、按压、倒、读数字和符号、铰接物体（抽屉/盖子）。
   2026-11-10 晚新增（见 CHANGELOG）：两臂并行（`ctx.parallel`、工位锁）、空中交接 `handover.py`（长物体；调试中）、持工具和扫 `tooluse.py`（调试中）、
   下放到碰到为止 `S.lower_until_contact`、搬运中滑落检测、带转向放置的可达性检查（`plan_pick(reach=fn(pos, R))`）。
   已经有的见 §7，先看能不能拼出来。

## 4. 冻结和登记 V1R
库是共享的，所以每个任务冻结**自己的快照**，不影响别人继续改工作副本：
```bash
cd /root/robodojo/skills
bash tools/freeze.sh <task>_V1R --scripts <task>      # 整个库 + 只留你的脚本（含 _<task>* 辅助模块）-> versions/<task>_V1R/，带 MD5SUMS
flock /root/robodojo/tasks.json.lock python3 tools/register.py <task> V1R --cwd /root/robodojo/skills/versions/<task>_V1R --current --note "<一句话做法>"
```
- `register.py` 新建/更新条目 `<task>@skills`：policy `Leap_OS_Preview`，gpuq owner 和端口段沿用该任务原条目的（owner = 任务名），结果在 `overlays/<task>/eval_result/RoboDojo`。任务原来的条目（网格专家轨道）不动。
- 快照不覆盖：冻结后发现问题，修完用新名字（`<task>_V2R`，版本 V2R）。只有跑完全部官方 seed 的那个版本算数。
- 这些是“任务快照”的分数。验证榜要求所有任务同一个系统：之后库负责人会切一个全局 `versions/V1R`（含所有脚本）统一重跑，那才是最终数字。

## 5. 命令（作业 owner = 任务名；开发 priority 0，官方由 eval_official 设为 1）
```bash
cd /root/robodojo/skills; source /root/envs/robodojo/bin/activate
# 指令只命中自己的脚本 + 静态自查（CPU，几秒）
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD:/root/robodojo/RoboDojo/XPolicyLab python tests/test_ground.py --task <task> --script <task>
python3 tools/check_script.py <task>
# 留出评测（进程内，RoboDojo 自己的循环和打分；seed >= 100；第一个参数是任务目录名，模式由 --task_name 定）
gpuq submit --owner <task> --name <task>_h1 --mem 26 --timeout 5400 -- bash -lc "bash /root/robodojo/skills/tools/run_inproc.sh <task> \$GPUQ_GPU tools/eval_inproc.py --task_name <task 或 task_random> --seed 101 --first 0 --num_envs 10 --batches 2 --tag <task>_h1 --dump > /root/robodojo/skills/logs/<task>_h1.log 2>&1"
tr "\r" "\n" < logs/<task>_h1.log | grep -a "^\[inproc\]\|^\[result\]\|^Traceback"          # 结果；每个 env 的事件: grep -a "^\[log\] layout N "
python tools/dump_png.py outputs/tmp_<task> outputs/inproc/<task>_h1/dump/s101_000_*.npz       # --dump 存的每次看的图 + 掩码
# 官方路线：先冒烟 2 局，再全量（seed 0 1 2 × 所有模式）
python3 /root/robodojo/eval_official.py --task <task>@skills --version V1R --episodes 2 --seeds 0
python3 /root/robodojo/eval_official.py --task <task>@skills --version V1R
python3 /root/robodojo/eval_official.py --task <task>@skills --version V1R --results           # 冒烟的结果要加 --tag smoke2
```
- 官方日志：`logs/official/<run>_{launcher,server,ws,eval}.log`；`server.log` 里每批结束有每个 env 的 `[run] ...` 事件行。
- 10 个带相机的 env 约 1 步/秒；显存按 26 GB 报。脚本里的事件用 `ctx.note(...)` 记，结果摘要写 `ctx.result[...]`，都会进日志。
- 没有留出布局就用该任务旧目录里的生成工具建到它的 `RoboDojo*/Assets/Eval_Layout/.../<seed>/`（那是任务自己的目录，按它 README 的命令做）。
- 多视角采集和感知精度表（想量某类物体估计得准不准时用）：README“怎么跑”。

## 6. 写 `ready_for_audit` 之前必须全过

**提示词规则（用户 2026-11-11）。** 提示词里的词只有两个来源：运行时从指令里取出来的（`ground.phrase_prompts(名词短语)`、`ground.colour_words`、正则的分组），
和通用的类别词 / 同义词（"card"、"coaster"、"box"、"small object"）。描述某一个资产长什么样的词不许写：材质和外观（wooden、metal、plastic、glass、paper、
gold、shiny …）、颜色（red、black、white …）。原因：random 模式会重新随机材质、颜色、纹理、灯光，这种提示词正好在考泛化的地方把效果拉低
（某任务垫子的提示词带 "wooden"：standard 98，random 63）；random 对学习方法是扰动，对我们的策略不应该有影响。
- 指令自己说了颜色或材质（"red buttons"、"wooden blocks"、"gray pad"）：从指令文字里取，不要在脚本里再写一遍。
- 要按颜色分辨时：颜色词从指令来（`ground.colour_words`），再用 `seg.by_colour` / `seg.colour_name` / `colours.py` 在图上量；颜色名到色相的表（字典的键、名字里带 colour 的词表）不算提示词。
- 确实不是提示词却被拦了（很少）：在那一行末尾写 `# prompt-ok: <原因>`，它会变成给审计看的 NOTE。不许用它放过真的外观词。
- `check_script.py` 判“是不是提示词”的办法：材质词——出现在列表 / 元组里或作为调用参数的短字符串；颜色词——传给 see / inspect / scene / by_colour … 的，
  或者关键字 / 变量名里带 prompt、texts、labels、vocab、synonym、nouns、words 的。`note()`、报错文字、`ctx.result[...]`、字典的键、比较（`"wooden" in x`）不算。
  短语的最后一个词如果本身是个东西（"orange"、"a drinking glass"、"toilet paper"）不算。

1. `tests/test_ground.py --task <task> --script <task>` 通过（指令只命中你的脚本，没有 CLASH）。
2. `tools/check_script.py <task>` PASS：不 import `rdskills.dev`，不 import 旧代码或白名单外的包（§2：复制，不 import），不动 `sys.path`，没有写死的机器路径，
   不读任务目录或 Assets，代码里没有任务名/模式名，没有仿真句柄，**提示词里没有材质 / 外观词和写死的颜色词**（见下面“提示词规则”）。
   `tools/freeze.sh <task>_V1R --scripts <task>` 冻结前会自己跑这一步，FAIL 就不冻结。
3. 自己再读一遍脚本：没有从任务配置抄来的位置/朝向/尺寸常数，没有“公开布局恰好如此”的假设，搜索范围是手够得着的桌面而不是配置范围；
   物体的尺寸、位置、身份、对应关系都来自观测；常识性的类别先验（“碗是空心的”“杯子口朝下也能抓”）可以，写在注释里。
4. 动作方式和指令一致：指令里写的每一步都做了（推、扫、交接、按顺序、最后复位），没有用别的方式绕过去。
5. 留出布局：每个模式 ≥ 20 个布局，同一份代码，数字写进 `tasks_dev/<task>/STATUS.md`，并和旧网格专家的数字并排写。
5a. **新版本（V2R 起）**：同一组留出布局上旧版快照 vs 新版快照的对比（旧版 x/n → 新版 y/n），新版明显更好才冻结、跑官方；没有提升就不跑官方（用户 2026-11-11："我们每个版本要自己迭代完有evidence提升才去跑官方eval"）。
    - 噪声底线（11-11 09:04 实测：同一份代码跑两遍，100 个留出布局里 6 个成败会翻）：多赢的局数至少约 3 局 / 50（或两边各跑两遍、两遍都更好）才算“明显更好”；判定标准在看结果之前写下来。
6. 官方冒烟 2 局跑通；快照已冻结（MD5SUMS）、已登记；官方 seed 0 1 2 × 所有模式跑完，`--results` 有均值。
7. 没有在公开 seed 上调过参（看过公开失败再改的东西要写明，并说明为什么是通用修正）。
8. 该提的 `requests/<task>.md` 都提了；`_<task>*.py` 里只剩确实只属于这个任务的代码。
然后按 ACCOUNT2.md §6 在 `REPORTS.log` 写 `ready_for_audit`，附公开分数、留出分数、快照路径。

## 7. 现有技能速查（细节看 docstring）
约定：`ctx` 是这个 env 的 Agent；手臂 0 = 左、1 = 右；env 系 x 向右、y 远离机器人、z 向上，桌面 z = 0.765；夹爪指令 1 开、0 合；
`ctx.q` (2,6) 关节、`ctx.grip` (2,) 夹爪读数、`ctx.t` 已走步数、`ctx.instruction`、`ctx.mem`（脚本自己的记忆）、`ctx.note()`、`ctx.result`。
`yield from ctx.run({arm: motion})` 跑运动原语；`x = yield from ctx.call(fn, *args, pool="gpu"|"cpu")` 把感知/规划放到工作线程（期间手不动）。

| 用途 | 调用 | 说明 |
|---|---|---|
| 让开头部相机 | `S.observe_pose(ctx)` | 两手抬高后撤，约 17 步 |
| 找东西 | `found = yield from S.see(ctx, prompts, consensus=False)` | SAM 3 在头部图上；`Found.mask/.score/.xy`；`consensus=True` 时多个提示词都认的排前面 |
| 全场粗看 | `yield from S.scene(ctx)`；`S.obstacles_except(ctx, mask)` | 桌上所有东西的粗形状（单目深度），给避碰和“别的东西”掩码用 |
| 精确量一个物体 | `est = yield from S.inspect(ctx, found, prompts, looks=("low","top"))` | 腕部低看定高度、俯看定轮廓；`Estimate.centre/size/yaw/height/points`；每个看位 20–30 步 |
| 碗沿 / 顶面 | `O.rim_circle(est)`、`O.top_centre(est)` | |
| 抓 | `held = yield from S.pick(ctx, est, lift=..., cands=None, reach=None, relook=None)` | 默认从感知形状搜顶抓/侧抓；`cands=G.rim_grasps(est)` 捏碗沿；抓空/滑落自动重试；`reach` 保证后面要去的位置够得着 |
| 搬和放 | `yield from S.transport(ctx, held, target_xy, carry_bottom, release_bottom, ref_xy=None)` | 直上、平移、直下、松手、抬起；`S.tcp_for` 算手该去哪 |
| 叠一摞 | `yield from stacking.build_stack(ctx, prompts, n_want, nest, budget)` | `nest=True` 嵌套（碗），`False` 叠放（方块）；方块留出第一次 4/10，还要调 |
| 桌面上的形状和位姿 | `PL.footprint`、`PL.register(src, dst)`、`PL.hull_edges`、`S.plane_look` | 足迹栅格、把一个轮廓配到另一个上（SE(2)）、近看跟踪 |
| 推 | `PU.choose(shape, goal)` → `PU.plan_stroke(...)` → `S.run_stroke(ctx, stroke)` | 只推平边；先到目标后方再直推到位；看 `scripts/push.py` 的闭环写法 |
| 失败后重定位 | `est2, info = yield from S.track_estimate(ctx, est, arm, prompts)` | 物体在桌上被碰动后用 |
| 收尾 | `S.retreat(ctx, arm)`、`S.go_home(ctx)`、`S.hold(ctx)` | 很多任务要两手回到起始位才算成功 |
| 颜色、指令里的词 | `seg.median_hsv`、`seg.colour_name`、`skills.lab_of`、`ground.phrase_prompts`、`ground.colour_words` | |
| 运动原语 | `motion.JointMove / Line / Path / Chain / Grip / Hold / Wait`、`safe_joint_move` | 自己拼动作时用；IK 用 `ctx.arms.solve / follow / solve_many`，避碰 `ctx.arms.clear` |

经验数字：一次抓 ~45 步，一次搬放 60–85 步，一次推 + 看 40–60 步；夹爪读数空手 < 0.006、3 mm 薄壁 0.012–0.023、普通物体 > 0.06；
多相机（低看 + 俯看）中心误差约 1 mm，只有头部一眼时 3 mm 到 2 cm（碗）。更多坑在 `HANDOVER.md` §7。

- **2026-11-11 用户规则：我们的方案只做 offline code + RL**。别人的榜单方案只能借鉴思路写进离线代码，不在评测时调大模型/VLM 规划或读图，不拿 VLA/WAM 在示范上训练当策略；感知工具（SAM 3、VGGT、单目深度）照旧。可借鉴的各任务提示和通用做法见 /root/robodojo/LEADERBOARD_IDEAS.md（NAS: /mnt/nas/zidong/robodojo_rr/LEADERBOARD_IDEAS.md），开新版本前先读。
