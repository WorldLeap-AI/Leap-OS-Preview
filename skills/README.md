# rdskills：RoboDojo 真机可行技能库（real-robot track）

全部在仿真（kt4 上的 RoboDojo / Isaac）里开发和评测；“真机轨道”的意思是策略只用真机也能拿到的输入，不用任何 hack。
状态见 `STATUS.md`，交接见 `HANDOVER.md`。

## 规则（用户 2026-11-10）

- **部署时只用**：头部相机 + 两个腕部相机的 RGB、关节角、指令文字、机器人模型（URDF、夹爪几何）、相机内外参和手眼标定、桌面高度、
  机器人自身结构（头部相机支架）、通用预训练模型（SAM 3、单目深度）。
- **不用**：benchmark 的物体网格 / 贴图 / 资产元数据 / 逐实例常数，仿真物理量，任务配置或布局里的事实，打分代码的漏洞；技能里不按任务名或模式名分支。
- **多相机是几何主路线**：腕部相机位姿 = 正运动学 × 手眼标定，把它移到已知位姿看，和头部相机一起做视觉外壳；单目深度只做第一眼粗看。
- **任务按名字做**：推就是推（`rdskills/push.py`），不夹着滑。
- 仿真真值只在 `rdskills/dev/` 和 `tools/` 的开发工具里出现（标签、留出评测），策略不依赖。公开 seed 0–2 不调参，开发只用 seed ≥ 100 的留出布局。
- 旧网格专家（`tasks/*/versions/`）原样保留，是另一条“网格专家”轨道。本库不读它们的任何文件。

## 一套系统怎么跑所有任务

```
RoboDojo eval client ──ws── XPolicyLab/policy/Leap_OS_Preview（adapter/Leap_OS_Preview，统一转发器）──socket── tools/server.py（rdskills.policy.Policy）
```

- `Policy`（`rdskills/policy.py`）：每个 env 一个 `Agent`，跑一个**脚本**（Python 生成器，每个控制步 yield 一次，用 `yield from skills.xxx(ctx, ...)` 调技能）。
  感知和规划作业进工作线程（GPU 1 个、CPU 4 个），等作业的 env 原地不动，一次调用最多等 40 s。两只手可以各跑一个子脚本（`ctx.parallel`），共用的地方用工位锁（`ctx.ws`）。
- 脚本由**指令文字**选（`rdskills/ground.py`：`@script(正则)` 注册，匹配 `obs["instruction"]`），不看任务名。`rdskills/scripts/` 里每个文件一个脚本，
  包导入时自动注册（导入失败的只报错、被跳过）。`tests/test_ground.py` 检查 42 条指令各自只命中一个脚本。
- 库负责人自己的三个验证脚本：
  | 指令 | 脚本 | 用到的技能 |
  |---|---|---|
  | `Pick up the <物体> by N cm.` | `scripts/pickup.py` | observe_pose、see（提示词共识）、scene、inspect（低看 + 俯看）、pick |
  | `Stack the three bowls together.` | `scripts/stack.py` → `stacking.build_stack(nest=True)` | see、inspect、rim_grasps、pick、transport（下放到碰到为止）、两手并行 + 工位锁 |
  | `Push the <物体> to align it precisely with the <目标>.` | `scripts/push.py` | inspect、planar.footprint / register、push.choose / plan_stroke、plane_look |
  其余任务的脚本由各任务的移植 agent 写在 `rdskills/scripts/<task>.py`（规范见 `PORTING.md`，技能申请在 `requests/<task>.md`，共享模块改动记在 `CHANGELOG.md`）。
- 转发器、服务器、启动脚本（`tools/eval_official.sh`）对所有任务完全一样，只有 RoboDojo 建哪个环境（TASK）不同。
- 官方评测跑的是冻结的快照 `versions/<名字>/`（`tools/freeze.sh`），不是工作副本。

## 结构

```
rdskills/
  calib.py        机器人 / 夹爪 / 相机 / 桌面 / 相机支架的标定常数；夹爪读数 ↔ 指缝（gap_of_reading / reading_for）
  kin.py          URDF FK、批量 DLS IK、Arms（solve / follow / solve_many；body(half=) / clear / path_clear / gap 本体避碰模型）
  cameras.py      Cam、head_cam、topview、triangulate、WristRig（腕部相机 = FK × 手眼；solve_view / plan_look / plan_top_look 带避碰的看位规划）、robot_mask
  seg.py          SAM 3：多提示词共享一次视觉编码、candidates（桌面过滤 + 去重）、consensus（多个提示词都认的物体）
  hull.py         视觉外壳 carve（遮挡只算比目标更近的物体和自己的手指）、tighten_top（轮廓刚好需要的最低顶面）、visible_from、up_cut（掩码是不是在“上”那一边被图像切掉）
  objects.py      Estimate（点、中心、长短边、yaw、高度）、from_head / from_depth / from_views、associate（腕部图里找同一个物体）、occluders、rim_circle
  depth.py        单目度量深度（Depth Anything V2 Metric、Depth Pro）+ 用标定桌面重标定（只做第一眼粗看）
  planar.py       桌面平面几何：掩码投到水平面的度量栅格、直立体的足迹、形状配准 register（SE(2)）、凸包边 hull_edges
  grasp_search.py 点集上的两指抓法搜索（顶抓、侧抓）
  grasp.py        从感知形状规划抓取：candidates（aim= 指定点附近、axis_yaw= 对齐主轴）、plan_pick（批量 IK、倾角、翻转、障碍）、rim_grasps（碗沿捏法）、round_top_grasps
  push.py         推：choose（下一推：转 / 斜着直推 / 过质心的短推）、plan_stroke（整条推的 IK 规划，叉形两指或闭指）、look_pose
  stacking.py     叠放：build_stack（实心叠 / 嵌套；两手并行；on_stack 判断在不在摞上）
  handover.py     空中交接：plan（交接位姿 + 接的手的抓法；down= 指定交接时朝下的一侧）、handover（技能）；长柄工具用 handover_hanging（工具垂着交，照人类演示；hang_plan / hang_rotation）
  tooluse.py      手里的工具：analyse（从手里物体的形状读出柄的轴线、工作部分、朝下的一侧）、plan_sweep / sweep（工作边贴着桌面扫一道）、handle_and_body；
                  挂在指间的工具：laid_tool / plan_sweep_laid / sweep_laid（借桌面放平，沿闭合轴横扫）
  pouring.py      倒：side_grasps（侧抓直立容器）、plan_pour（绕手的指向轴侧倒，全程 IK 可跟）、pour、put_back；skills.side_centre 腕部相机横向对中
  mv_vggt.py      可选：VGGT-1B 多视角深度的薄封装（available / depths / why）。代码和权重在库外，没装就返回 None；没有脚本用它（RELEASE.md §6）
  --- 下面这些是第一批任务 agent 写的、留出仿真验证后原样并进来的（来源和验证数字见各模块开头和 CHANGELOG）---
  shapes.py       头部一张图量直立方块（block_from_mask / find_blocks）和细长直物体的底边（edge_from_mask / find_edge）       ← align_blocks
  twoarm.py       两臂锁步：follow_poses、lockstep、stops（两只手推 / 搬同一个长东西）                                        ← align_blocks
  jobs.py         两只手按顺序做一串“状态变化必须一个接一个发生”的作业：gate、choose_arms、reach_arms、run_workers             ← cover_blocks
  insertion.py    躺着的圆柱（lying_rod）、顶板和圆孔（holes、plate_height）、横抓 → 竖起 → 下插的规划件（plan_grasp、line_traj）  ← insert_tubes
  flat.py         平放物体按轮廓处理：俯看位规划、一次俯看量足迹和高度、亚度级配准、对齐主轴的抓法、带转向的抓放（plan_move、carry_turn）   ← swap_T
  ordered.py      按给定顺序两臂叠放（plan / run_plan / leg / worker）                                                         ← stack_blocks_by_language
  colours.py      颜色词一对一匹配（ground_job、hue_of、colour_cost）                                                         ← stack_blocks_by_language
  survey.py       观察位一次量全场（survey / survey_job、look_plans、稳健高度）；twoarm.close_both 两手同一步合爪              ← build_tower
  containers.py   放进开口容器：Box / box_of、slot_xy、plan_put（转向 × 前倾 × 挪位）、put_in、plan_jobs、relay_spot              ← classify_objects
  grouping.py     找容器和散件；不给类名时按通用词表向量精确分组（containers、proposals、signatures、partition、look_job）      ← classify_objects
  fronts.py       物体哪头是“前”（FRONT_RULES、front_of：低的一端 / 宽的一端 / 窄的一端 / 部件词）                            ← pack_objects_into_box
  disc_plan.py / disc_vision.py / disc_steps.py   薄片（硬币）：从托里取、指尖对指尖交接、窄缝定位和对准下插              ← deposit_coin
  roundbody.py / roundbody_moves.py   圆柱体（瓶、罐）：形状和捏法、容器开口、避障的高位路线、扫掠检查、两臂交接           ← put_bottles_into_dustbin
  slots.py        窄缝的名字汇总（fit_slot、slot_relative、insert_edge …，实现在 disc_*）
  handover_small.py   小东西空中交接的名字汇总（plan_tip_to_tip / give_tip / take_tip；plan_handover / give / receive）
  watch.py        看别人操作：拿走了哪些、什么顺序、长什么样（Watcher、embed_job、match）                                      ← imitate_sorting_sequence
  tall.py         高而圆的东西的竖直抓法（width_profile、grasp_height、grasp_cands）；选一套相似物体 choose_set                ← sort_nesting_dolls_by_size
  zones.py        两臂沿一排按分界线分区作业（acquire、Job、arm_jobs、run_jobs）                                              ← sort_nesting_dolls_by_size
  sticks.py       细长物体：俯看测量、抓、手里竖起、举着容器往里放（plan_insert 还不稳）                                      ← fill_pen_holder
  lanes.py        两手声明要扫过的桌面折线，不冲突才下手（Lanes、wait_lane）；单臂 look / carry                               ← classify_objects_by_language
  kinds.py        一个看位量所有物体，类别词之间竞争分类（perceive、objects_from、containers_from）                           ← classify_objects_by_language
  tiles.py        一局牌：等对手做完、什么被碰倒、平面矩形校正、同种牌面配对（Watch、change_regions、rectify、row_strip、match）   ← make_kong
  tiles_moves.py  推倒立着的盒子；短物体空中交接后竖着放下（push_plan、tip_over、plan_draw、giver、taker）                     ← make_kong
  board.py        棋盘和格子占用、对手是否还在动、两相机平面扫描量平顶高度（motion、cell_change、surface_height、Board）        ← play_tic_tac_toe
  twist.py        绕手的指向轴拧（关节 6 棘轮，不需要螺距）（Twist、twist_window、sym_headings）                               ← fasten_screws
  axisfit.py      竖直对称体的轴线（两斜视角轮廓中线交会）、正棱柱轮廓拟合，亚毫米（axis_line、axis_xy、nut_fit）              ← fasten_screws
  flat_grips.py   薄平块的抓法：两指正对直边；转正放到指定点、桌上中转点（flat_grasps、place_T、free_spots）                   ← arrange_largest_number
  glyphs.py       读数字和算术符号（俯视轮廓，Hershey 字体全圈匹配）、算式求解；底可能会变（read_digit、symbol_on_disc、answers） ← solve_equation
  glyphs_flat.py  平放数字块：值 + “上”的朝向 + 领先幅度（read、read_as、refine_up、colour_refine）                            ← arrange_largest_number
  glyphs_filled.py glyphs_flat 的 read / read_as 加一份“孔填满”的模板：小孔看不见时 6 / 8 / 9 不再读成 5 ← arrange_largest_number（V2R）
  glyphs_cards.py 卡片上印的数字：四角单应校正 + 模板相关 + 孔洞拓扑（read_card、read_digit、vote、card_base）                 ← press_by_number
  maskcolour.py   按颜色重画 SAM 掩码，把小孔找回来（refine）                                                                  ← solve_equation
  leanreach.py    伸到远处时手腕逐步前倾的 IK：竖直够不着才倾，沿路径倾角只增、每点最多 4°（lean、solve_down、follow）         ← fold_clothes
  pressing.py     按按钮：按一次（press）；按准确次数、每次靠手被顶住确认（Button、goto、press_once、press_n）；两手按顺序做一串按压（button_arms、run_jobs） ← press_by_number、swap_blocks
  striking.py     手里的工具（捏圆柄 = 铰）：InHand、腕部相机量转角（ball_in_image、fit_turn、measure_job）；敲一排目标（plan_go、plan_down） ← play_Xylophone
  tipping.py      把手里的开口容器倒进窄口高目标：瞄准杯沿出料点、整只手对目标整个外壳留余量、出料段只降不升、批量 IK（plan_tip、Cup、Vase、cup_in_hand、tilt_profile） ← pour_balls_into_vase
  vessels.py      圆的容器：杯口不被把手带偏（mouth_of）、高瓶子的瓶身不用俯看裁剪（bottle_body / body_circle）、按“倒时不用转手”排序的侧抓、量到的圆柱当障碍点 ← pour_liquid_into_cup
  pour_upright.py 倒的规划和动作：只接受“瓶子能保持直立搬到起点”的倒向（carry_moves、joint_carry），返回 PourPlan 以便再歪一次（tip_again）；pouring.py 不变 ← pour_liquid_into_cup
  pour_among.py   在一排瓶子和碗之间倒：别的东西做成高度图、瓶子和整只手都留余量（plan_tip、TopMap），倾倒速度曲线是参数，抓和倒一起规划（plan_take_and_tip），圆物体按最窄平板量（round_section、profile_of）← pour_by_language
  conveyor_move.py / conveyor_see.py / conveyor_track.py  传送带：跟带走的定时抓取（Follow、plan_target、plan_basket）、带上物体和外观配对（describe、similarity）、接触点跟踪和带速（Track、Belief）、两视角测细横杆（bar_two_views_job）← pick_from_conveyor_by_image
  belt_move.py / belt_see.py  传送带的另一套实现：选手和相遇点、跟带走的定时抓取（plan_catch、Catch、Follow）；带系轨迹和带速（Belt、Track）、多时刻投票外壳（vote_hull、belt_estimate_job）、外观记忆（lab_hist、match_score）← match_and_pick_from_conveyor（V1R）
  holding.py      夹持：手指位置控制器的规律（squeeze / dip）、单边夹持的判断（one_sided）、默认关闭的开关 RDSK_HOLD（closed / lead / even / check / ramp）；机制和留出对比见 tasks_dev/skills/HOLD_notes.md
  assign.py       一句指令里多个名词一次找全、一对一分配（look_job、prompts_for、whole_of）；大物体取整体掩码而不是部件（whole_view_job）← organize_table
  racks.py        挂东西的架子（竖杆 + 直的斜木钉）：多视角外壳、辐条投票、每根木钉的中心线多视角求交（rack_job、analyse、find_spokes、refine_peg）；杯壁半径（wall_radius_at、cup_shape）← hang_mugs（V2R）
  placing.py      整理类动作：托住式侧抓（overhang_grasps：手指夹在窄处、上面宽的部分压在手指上）、放到抬高的目标上（top_face、spots_on_top）、整条搬运路径的可达检查和拐点（place_reach、choose_via、carry）、松手后退（release_back）、推到盖住目标（cover_target、plan_push）← organize_table（V2R）
  motion.py       JointMove（停滞检测）/ Line / Path / Chain / Grip / Hold / Wait / Do、safe_joint_move、Workspace
  skills.py       技能（生成器）：observe_pose、see、scene、estimate_all、inspect、pick、transport、lower_until_contact、in_hand、retreat、release、
                  run_stroke、plane_look、track_estimate、wait_until、claim、go_home、finish、hold
                  （handover.handover / refit、tooluse.sweep、stacking.build_stack、jobs.run_workers 也是技能生成器，在各自模块里）
  policy.py       通用策略壳   ground.py  指令 → 脚本   scripts/  薄脚本   data/wrist_self_open.npz  腕部图里自己手指的标定掩码
  dev/            只在开发里用：sim_env.py（进程内官方 env，可加真值深度 / 外参）、truth.py（物体真值）
adapter/Leap_OS_Preview/  XPolicyLab 统一转发器（deploy.py 是普通 episode 循环）
tools/
  collect_views.py   多视角数据采集（留出布局）      eval_perception.py  感知精度表（单目 vs 多相机）
  eval_inproc.py     进程内留出评测（RoboDojo 自己的循环和打分；--script 强制跑一个开发脚本） server.py + eval_official.sh  官方路线
  register.py        在 tasks.json 登记 `<task>@skills`    freeze.sh  冻结快照    check_script.py  脚本静态自查（`--all` 全部脚本、`--lib` 共享模块的开源检查）
  run_inproc.sh / run_gpu.sh / make_overlay.sh  启动与私有 overlay    probe_prompts.py / views_summary.py / inspect_views.py / dump_png.py  小工具
tests/              CPU 单测：test_looks、test_planar、test_push、test_parallel、test_ground（+ instructions.json）、test_estimate_all、test_small（小件 + 交接 / 工具 / 扫的运动学）、test_whole（近看掩码：部件让给整件）
PORTING.md  移植规范    RELEASE.md  开源前的清单    CHANGELOG.md  共享模块改动记录    requests/  各任务的技能申请和回复    tasks_dev/<task>/  各任务自己的笔记和小工具
versions/  冻结快照    weights/  下载的模型    outputs/  数据和结果    overlays/<task>/  私有 RoboDojo overlay（只读各 task 的 RoboDojo 副本）    logs/
```

## 验证任务：真机轨道 vs 网格专家

留出 = 进程内、seed ≥ 100 的布局（开发用）；官方 = `eval_official.py` 的公开 seed 0/1/2，每个 50 局，没在上面调过参。

| 任务 | 真机轨道（本库） | 网格专家（旧轨道） | 说明 |
|---|---|---|---|
| general_pickup | **官方 V1R 82.0**（84.0 / 84.0 / 78.0，各 50 局；主会话已审计通过）；留出 73–80% | 官方 V1 84.0（86 / 90 / 76） | 剩下的失败主要是大件 / 软的东西（玩偶、平底锅、甜甜圈、胶枪）抓不住 |
| push_T | **官方 V2R standard 82.7**（84 / 88 / 76）、**random 82.7**（92 / 64 / 92），各 25 局，11-11 05:38 审计通过；留出对 V1R 快照 20/32 → 29/32、15/20 → 18/20。笼式推：手指张开跨在竖杆两侧，一次接触里转 → 推 → 转（照人类演示）。<br>**官方 V1R standard 62.7**（56 / 76 / 56）、**random 64.0**（56 / 76 / 60），各 25 局；真推。留出 s101 13/16、s102 9/16 | 官方 V1 100 / 100 | 这个 T 只有一条能稳定推的边（横梁顶边 5.2 cm），其余靠原地转；600 步里最多 10–12 推。失败：步数用完仍在推、把灰垫子当成块（工作副本已修）、块压在垫子上。不再迭代，留给 RL |
| stack_bowls | **官方 V2R standard 93.9**（96.6 / 92.6 / 92.6）、**random 88.5**（86.4 / 89.8 / 89.2），各 25 局，11-11 05:40 审计通过；留出（对照 = 同一份代码关掉两处改动）random 18/28 → 23/28、standard 17/20 → 18/20。指令里的个数是硬约束 + 搬运加快。<br>**官方 V1R standard 86.2**（79.6 / 85.8 / 93.2）、**random 72.4**（65.4 / 76.2 / 75.6），各 25 局；留出 s101 17/20 | 官方 V1 97.7 / 93.9 | 量碗 1 mm 以内。关键是在嵌套高度上方 3 cm 松手：下放到碰到时，碗壁外侧的手指会顶歪或拖走底碗。剩下的失败是底碗要先挪到中间的布局和 16 cm 大碗 |
| sweep_blocks | **官方 V1R standard 0.0**（0 / 0 / 0）、**random 0.0**（0 / 0 / 0），各 25 局；照人类演示交接 + 放平横扫。留出 s101 0/8（交接 7/8、簸箕抓放 7/7、6 局各扫 4–5 道） | 官方 94.7 / 81.3（网格专家不扫，逐个抓放进簸箕，做法不可比） | 官方里交接成约六成（standard 43/60、random 27/55），成了的几乎都扫了几道，但没有一局把方块全扫进簸箕：远处一条够不着、方块停在口沿、簸箕被顶退；random 另有约两成一开始没找到工具。失败模式见 STATUS 11-11 01:30 / 04:00。V2R 在做（`tasks_dev/skills/V2R_sweep_notes.md`） |

## 42 个任务的移植状态（2026-11-11 00:50）

所有任务都已认领（`/root/robodojo/claims.json`；进度看 `/root/robodojo/REPORTS.log` 和看板，这里不重复分数）：
- 库负责人（skills 会话）：general_pickup、push_T、stack_bowls（三个验证任务，都停在 V1R）和 sweep_blocks（工具 + 交接 + 扫这组技能的验证，V1R 官方 0.0）。11-11 03:20 起按用户的安排做第二版：push_T、stack_bowls 的 V2R 05:37 交了（等审计），sweep_blocks 的新流程还没有成功的局，general_pickup 还没开始。
- acct2 的任务 agent：其余全部。第一批 20 个大多已冻结 V1R 并跑了官方；第二批（数字 / 符号、倒、传送带、插钥匙、麻将、井字棋、木琴、拧螺丝、整理桌面等）11-10 23 点后陆续开工。
  每个任务一个 `rdskills/scripts/<task>.py` + `_<task>*.py`，需求走 `requests/<task>.md`，验证过的代码原样并进共享模块（CHANGELOG 里的“合并”条目）。

第二批要用的技能，库里现在有什么（“验证过” = 有留出仿真数字）：

| 技能 | 模块 | 状态 |
|---|---|---|
| 长柄工具的空中交接 | `handover.handover_hanging` | 照人类演示让工具垂着交。仿真里交接成过 7/8（柄朝下挂）；“工作部分朝下挂”是用工具所需要的，还在调 |
| 挂在指间的工具：放平、沿闭合轴横扫 | `tooluse.laid_tool / plan_sweep_laid / sweep_laid` | CPU 运动学 40/40；仿真里方块被扫动过 12–34 cm、上过簸箕，还没有成功的局 |
| 短物体 / 小东西的空中交接 | `handover.handover`、`handover_small.py`（硬币指尖对指尖、圆柱体） | 硬币、瓶子的两套验证过（掉落约 1/10、交接 10/16）；通用的 `handover` 在刷子上只有 1/8–6/8 |
| 倒 | `pouring.py`（`side_grasps`、`plan_pour`、`pour`、`put_back`） | 留出 3–4/8：抓住且没掉的局全部倒成；瓶颈是 8.3 cm 的瓶子在 8.9 cm 的张口里的侧抓和夹持 |
| 侧抓前的腕部相机横向对中 | `skills.pick(centre_look=)`、`skills.side_centre` | 腕部图里找到物体的局 9/9 抓住；约一半的局找不到（原因未查） |
| 放进开口容器 | `containers.py`、`grouping.py` | 验证过（classify_objects 留出 19/20） |
| 窄缝定位和对准下插 | `disc_*.py`、`slots.py`；圆孔 `insertion.py` | 验证过（硬币、试管） |
| 看别人操作、外观配对 | `watch.py` | 验证过（imitate_sorting_sequence 13/13） |
| 读数字 / 符号 | 还在各任务的 `_<task>_read.py` 里（Hershey 字形模板 + 孔数，不用模型权重） | 只有离线数字；先在仿真里验证的那一版并成 `glyphs.py` |
| 抓传送带上的移动物体 | 两个传送带任务的 agent 在写 | 库里没有 |
| 合盖 / 铰接物体、拧、敲、布料 | — | 库里没有；相应任务的 agent 在各自的辅助文件里做 |

需要 RL / 学习的地方（脚本 + 感知够不到的精度或接触）：push_T（纯推 600 步内到位，官方 62.7）、hang_mugs 的挂入、fold_clothes，可能还有 fasten_screws 的拧和传送带上的定时抓取。
两指夹持的通病（夹紧力每个控制步从 0 重新爬升，东西在指间慢慢转 / 滑）让“拿着重东西做长动作”的任务都吃亏：倒、扫、叠碗都撞上了，办法只有缩短持物时间和让重力 / 桌面定姿态。

## 感知精度：单目 vs 多相机（留出 s100，对仿真真值）

`tools/eval_perception.py`，每个任务 20 个布局、40 个物体样本。参考值是物体真值包围盒（中心、顶高、俯视矩形）。
每格：中位数（中心 xy mm / 高度 mm / 朝向 °）。完整表（均值、p90、长短边）在 `outputs/perception/*_v4.md`。

| 物体 | 头部 + 5 cm 高度先验 | 单目 DA2（桌面重标定） | 单目 DepthPro（桌面重标定） | 头 + 腕部低看 | **头 + 低看 + 俯看** | 头 + 低看 + 俯看 + 第二方位 | 头 + 真值深度（上界） |
|---|---|---|---|---|---|---|---|
| general_pickup 桌上杂物 | 10.9 / 26.0 / 1.2 | 3.1 / 6.1 / 1.4 | 3.5 / 7.1 / 1.3 | 3.0 / 4.9 / 1.4 | **1.2 / 3.0 / 0.9** | 1.3 / 2.6 / 0.6 | 3.0 / 1.1 / 1.2 |
| stack_bowls 碗 | 20.0 / 8.0 / – | 23.0 / 13.0 / – | 28.4 / 24.0 / – | 20.1 / 2.5 / –（碗沿圈 2.3） | **0.6 / 0.0 / –** | 0.8 / 0.0 / – | 19.4 / 0.1 / – |
| push_T 的 T 块 | 8.7 / 37.0 / 9.0 | 3.9 / 3.0 / 3.9 | 3.2 / 5.0 / 5.0 | 2.2 / 2.5 / 1.9 | **0.6 / 0.0 / 1.0** | 0.5 / 0.0 / 0.6 | 2.9 / 1.0 / 3.6 |
| insert_tubes 玻璃试管 | 13.4 / 16.5 / 2.8 | 19.1 / 32.5 / 3.2 | 21.4 / 44.5 / 3.7 | 5.6 / 5.5 / 3.4 | 7.6 / 3.0 / 3.1 | 8.0 / 3.0 / 2.6 | 7.9 / 0.5 / 3.2 |

- 单目模型的原始度量深度差 0.4–1.2 m（相机 60° 俯视桌面，不在它们的训练分布里），必须用标定桌面拟合尺度和偏移才能用；拟合后桌面误差 2–3 mm，
  物体上 5–7 mm（普通小物体）、11–19 mm（碗）、43 mm（玻璃试管）。
- 多相机不受材质影响：只用轮廓和标定。碗的中心单目差 2 cm（看不到碗底在哪），加一个俯看是 0.6 mm。
- “头 + 真值深度”这一列说明单视角的上限：即使深度完全准，头部一个视角的足迹也只有 3 mm（杂物）到 2 cm（碗）。
- 外壳的三处关键做法（都在 `hull.py` / `objects.py`）：遮挡只算更近的物体；顶面削到轮廓刚好需要的高度（不削时高度中位误差 25–60 mm）；
  有俯看时把外壳裁到“从上面看到的轮廓”以内。
- 腕部图里找同一个物体（头部估计的锥投到腕部图里选掩码，4 个任务合计）：用单目高度裁过的锥 488/489 对，不裁 481/489。这是单目深度在这套系统里的用处。
- 腕部近看图上的单目深度（桌面重标定后，物体上的中位误差）：T 块 4 mm，杂物 9–13 mm，碗 13–14 mm，玻璃试管 102–121 mm。
- 代价：每个腕部看位 20–30 个控制步（0.8–1.2 s）+ SAM 3 0.4 s + 雕刻 0.02 s；单目 0 步、0.03 s（DA2）/ 0.15 s（DepthPro）。
- FK 算的腕部相机位姿对仿真真值：0.07 mm / 0.03°（`tools/inspect_views.py`）。
- VGGT-1B（可选模块 `rdskills/mv_vggt.py`，用户 11-10 批准“作为可选”）：acct2-store_tools_in_toolbox 离线实测工具箱内高度图（4 个俯看视角，对开发真值）中位 8 mm / p90 16 mm，
  结构对、边缘软，达不到 2–3 mm；目前没有脚本用它。没测：MASt3R、UniDepth。

## 下载的模型（hf-mirror，无 token）

| 目录 | 模型 | 来源 | 大小 |
|---|---|---|---|
| weights/depth_anything_v2_metric_indoor_large | Depth Anything V2 Metric Indoor Large | depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf | 1.3 GB |
| weights/depthpro | Depth Pro | apple/DepthPro-hf | 1.8 GB |
| weights/vggt_1b | VGGT-1B（可选；CC-BY-NC-4.0） | facebook/VGGT-1B | 5.0 GB；只有权重。代码（官方仓库，VGGT License）不在库里也不在 kt4 上，见 `RELEASE.md` §6 |

SAM 3 用全机唯一一份 `/root/robodojo/shared/weights/sam3`。

## 怎么跑

```bash
cd /root/robodojo/skills
# CPU 单测
source /root/envs/robodojo/bin/activate; for t in looks planar push parallel ground small whole; do CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD python tests/test_$t.py; done
# 采多视角数据（留出布局）+ 感知精度表
gpuq submit --owner skills --name views --mem 22 -- bash -lc "bash tools/run_inproc.sh push_T \$GPUQ_GPU tools/collect_views.py --task_name push_T --seed 100 --num_envs 10 --batches 2 > logs/views.log 2>&1"
gpuq submit --owner skills --name percep --mem 12 -- bash -lc "bash tools/run_gpu.sh \$GPUQ_GPU tools/eval_perception.py --views outputs/views/push_T > logs/percep.log 2>&1"
# 留出评测（进程内，RoboDojo 自己的循环和打分；--dump 存每次看的图和掩码）
gpuq submit --owner skills --name gp --mem 26 -- bash -lc "bash tools/run_inproc.sh general_pickup \$GPUQ_GPU tools/eval_inproc.py --task_name general_pickup --seed 101 --first 0 --num_envs 10 --batches 2 --tag gp_x > logs/gp_x.log 2>&1"
# 官方路线（tasks.json 的 <task>@skills 条目；先登记版本）
bash tools/freeze.sh general_pickup_V1R --scripts pickup
flock /root/robodojo/tasks.json.lock python3 tools/register.py general_pickup V1R --cwd /root/robodojo/skills/versions/general_pickup_V1R --current --owner skills --port-base 29000
python3 /root/robodojo/eval_official.py --task general_pickup@skills --version V1R            # seed 0 1 2
python3 /root/robodojo/eval_official.py --task general_pickup@skills --version V1R --results
```
