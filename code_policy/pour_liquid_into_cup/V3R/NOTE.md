# pour_liquid_into_cup 候选 p3（o2_pour，2026-12-05 CST）
来源：从计分 V2R（md5(MD5SUMS) 3d967954a46c118223f8bca2276dc329）拷贝后修改；本目录是 w/cand/pour_liquid_into_cup_p3 的逐字节拷贝，md5(MD5SUMS) 7f77fbc47ec1fc7f9d361593993eb7d8（留出 h461 跑的就是它）。FROZEN_V2R_origin.txt 是 V2R 的 FROZEN 原文（随拷贝带来，已在 MD5SUMS 里），本文件、FROZEN、p3_vs_V2R.diff 不在 MD5SUMS 里。完整差异：p3_vs_V2R.diff。

## 相对 V2R 改了什么
1. 进指路线（库 skills.py，候选内副本）：pick(approach_clear=...) + _safe_route / _leg_clear / _min_clear。V2R 的 safe_joint_move 只用 8 个采样查“直走”，不通就经高位 q_wide，但 q_wide → 悬停点那一段不查（std 50 局里 41 局走这条，6 局指尖 / 左腕相机扫倒瓶）。现在：悬停点优先放在量到的瓶顶以上，路线（直走 / 经 q_wide / 经正上方 / 先原地抬手 / 从悬停点后方进）每段按身体模型逐 0.02 rad 查对瓶和杯两个量到的圆柱（≥ 12 mm）和场景里别的东西的粗估点（不穿入），最后一段直线进指也查别的东西；当前抓法没有通的路线时再规划最多 3 个别的进指朝向，取最通的。
2. inspect（库 skills.py）：plan_h（单目没给高度时按 24 cm 规划侧看，否则侧看太近看不到瓶顶，外壳在 5 cm 猜测高度截断）；drop_bad_top（俯视一眼把侧看量到的高度砍到 60% 以下时丢掉这一眼：random 里俯视掩码只框到瓶盖一小块，瓶被量成 4 cm 高）。
3. 倒法（_pour_liquid_into_cup_pour.py）：plan_pour(clutter=...) 计算每个倒法方向的瓶外壳点和手的点离场景别的东西的最近距离（起倒位置、它正上方 4/8/12 cm、倾倒各角度、抬起和搬运那一段），≥ 12 mm 的方向按原代价先试，都不够就按距离从大到小试。原因：random 里瓶底在起倒位置旁碰到盒子 / 充电宝 / 麦片盒，瓶在手里转 4–55°，倒到杯外。
4. 脚本：上述三处的接线；新常数带 [src:hand-set]。没有新增的步数读取（ctx.t 两处是 V2R 原有的日志）；没有环境变量读取。

## 没带 [src] 标签的数（都在库里新加的路线函数里，运动规划参数，[src:hand-set]）
- 悬停高度候选：瓶顶 + 4.5 cm、瓶顶 + 2 cm、预抓取 + 10 / 6 / 3 cm、不悬停；“正上方”路线 +10 cm；下放直线 0.02 m/步；路线检查采样 0.02 rad；桌面比障碍物少 2 cm 余量；同一 IK 分支的关节差上限 1.2 / 1.0 rad；倒法 clutter 距离上限 0.2 m（只是截断）。
- 场景粗估点来自 S.scene（单目深度 + 头部掩码锥，比实物大）：只要求不穿入（soft_margin 0）。

## 证据
- 留出 h461（登记在 REPORTS，lock w/h461/*/lock.json）：见 STATUS.md / REPORTS 的 ready_for_official 行。
- check_snapshot：SNAPSHOT CHECK: PASS（环境变量读取 0）。
