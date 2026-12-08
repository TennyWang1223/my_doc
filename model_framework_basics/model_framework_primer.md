# 大模型推理的模型与框架基础（写给 kernel 开发者）

> 环境：AMD MI455X（gfx1250，每卡 256 个 CU），单机 4 卡；推理框架 ATOM，算子库 aiter，通信库 mori。
> 例子模型：DeepSeek-V4.1-Flash。
> 读者：熟悉 kernel（把 kernel 当作"已知输入、输出的数学函数"去高效实现），但不熟悉模型结构和推理框架。每一节都落到 kernel 的输入、输出、形状上。

---

## 目录

0. [贯穿全文的例子：线上 4 卡部署里 prefill 的一层](#0-贯穿全文的例子线上-4-卡部署里-prefill-的一层)
1. [Transformer 的一层](#1-transformer-的一层)
2. [prefill、decode 与 KV cache](#2-prefilldecode-与-kv-cache)
3. [MoE：专家、路由、共享专家](#3-moe专家路由共享专家)
4. [EP：dispatch 与 combine](#4-epdispatch-与-combine)
5. [集合通信](#5-集合通信)
6. [线上部署方式 DEP4](#6-线上部署方式-dep4)
7. [推理服务：批处理与 PD 分离](#7-推理服务批处理与-pd-分离)
8. [stream、event、graph](#8-streameventgraph)
9. [速查：概念对应到例子层的位置](#9-速查概念对应到例子层的位置)

---

## 0. 贯穿全文的例子：线上 4 卡部署里 prefill 的一层

后面每一节都会对照这个例子来讲，所以先把它交代清楚。

**模型**：DeepSeek-V4.1-Flash。

| 参数 | 值 |
|---|---|
| hidden size | 5120 |
| 层数 | 40 |
| attention 头数 | 64，每头 512 维；KV 头只有 1 个 |
| 路由专家 | 384 个，每个 token 选 6 个 |
| 共享专家 | 1 个 |
| 专家中间宽度 I | 2304 |

**部署方式**：4 张 MI455X，ATOM 按 DEP4 部署（attention 用 DP、MoE 用 EP，见第 6 节）。这是这个模型最常用的线上部署，MLPerf 推理测试用的就是它。

**一层由 5 步组成**（数字是 kernel 的执行顺序）：

```
[① mHC][② attention][③ mHC][④a 共享专家][④b router + top-k][⑤ MegaMoE]
```

| 步 | 是什么 | 讲解在哪 |
|---|---|---|
| ① ③ | mHC：V4 系列的"归一化 + 残差"。它维护 4 路残差，比普通 Transformer 的单路残差复杂一些，作用相同 | 第 1 节 |
| ② | attention | 第 1、2 节 |
| ④a | 共享专家 | 第 3 节 |
| ④b | router GEMM 和 top-k：给每个 token 选专家 | 第 3 节 |
| ⑤ | MegaMoE：aiter 在 gfx1250 上的融合 MoE 实现，包含跨卡的 dispatch/combine 和专家计算 | 第 3、4 节 |

**R**：这一步每张卡要处理的 token 行数。

**实测参考**（R = 4096，单位 µs）：

```
[① 48][② ≈545][③ 47][④ 132][⑤ ≈437]   合计约 1186 µs
```

测量条件：4 × MI455X；每一步都调用 ATOM 线上实际调用的 kernel，环境变量和线上启动脚本相同；输入和权重是随机数据（不影响耗时）；每卡 1 个请求，这段 4096 个 token 之前已有 32768 个 token 在 KV cache 里；每轮连续跑多层，取中位数，4 卡里取最慢的。

---

## 1. Transformer 的一层

- **token**：输入的文字会被切成一个个小单位，大约是一个词或半个词。每个 token 用一行 5120 个数表示，5120 叫 hidden size。
- 一次处理 T 个 token，就是一个 **[T, 5120]** 的矩阵，每一行是一个 token。
- 模型由 40 个结构相同的层堆叠而成，每层的输入和输出都是 [T, 5120]。

```
x [T,5120] ─┬─► RMSNorm ─► attention ─► (+) ─┬─► RMSNorm ─► FFN ─► (+) ─► 下一层
            └──────── 残差 ───────────────┘   └──────── 残差 ─────────┘
```

**图例**：RMSNorm 是逐行归一化；残差是把子层的输入原样留一份，加到子层的输出上。

**从 kernel 的角度看：**

| 子层 | 依次是哪些 kernel | 形状 |
|---|---|---|
| attention | RMSNorm → Q/K/V 投影 GEMM → attention 核心（softmax(Q·Kᵀ)·V）→ 输出投影 GEMM → 加残差 | [T,5120] → … → [T,5120] |
| FFN | RMSNorm → GEMM1 → 激活 → GEMM2 → 加残差 | 见下 |

**FFN 的形状变化**：

```
x [T, 5120] ─GEMM1 × [5120, 2I]─► h [T, 2I] ─拆成两半 g、u，算 SiLU(g)·u─► a [T, I] ─GEMM2 × [I, 5120]─► [T, 5120]
```

- 现在的模型用门控 FFN（SwiGLU）：它有 gate 和 up 两个权重矩阵，输入都是 x。实现时把两个矩阵拼成一个 [5120, 2I]，一次 GEMM 算完，所以 GEMM1 的输出是 [T, 2I]。
- 激活把这 2I 列拆成两半，做逐元素相乘，宽度降回 I。
- 有的实现把 GEMM1 和激活融合成一个 kernel，这时 [T, 2I] 只存在于 kernel 内部，kernel 的输出直接就是 [T, I]。例子层的共享专家就是这样：融合 kernel 是 `gate_up_silu_mxfp8_32`。

**最重要的一点：整层里只有 attention 核心会让行与行（token 与 token）发生依赖，其余 kernel 都是逐行独立的。** 正因为逐行独立，才能把不同的行送到不同的专家、甚至不同的卡上去算（第 3、4 节）。

**对应到例子层**：① ③ 就是这里的"RMSNorm + 残差"；② 是 attention；标准的 FFN 在 V4.1 里换成了 MoE，也就是 ④ ⑤。

---

## 2. prefill、decode 与 KV cache

**模型一次只生成一个 token。** 输入一段文字，模型输出"下一个 token"；把它接在后面，再算下一个，如此反复：

```
请求：prompt = [今天, 天气, 怎么样]

prefill（只跑 1 次）：[今天, 天气, 怎么样] ─► 模型 ─► "很"     这一次 T = 3
decode 第 1 步：      [很]                  ─► 模型 ─► "好"     这一次 T = 1
decode 第 2 步：      [好]                  ─► 模型 ─► "。"     这一次 T = 1
```

例如，一个 prompt 有 1000 个 token、要生成 3 个 token 的请求，一共跑 3 次前向：T 分别是 1000、1、1。

**KV cache**：attention 在算第 t 个 token 时，要用到它前面所有 token 的 K 和 V（attention 内部算出来的两个中间矩阵）。为了不每步都把前面重算一遍，每个 token 的 K、V 第一次算出来后就存起来（每层一份），这就是 KV cache。

```
                 KV cache（每层一份）
prefill：       写入 今天、天气、怎么样 的 K,V
decode 第 1 步：读 3 个旧的 K,V，算"很"，再写入"很"的 K,V
decode 第 2 步：读 4 个旧的 K,V，算"好"，再写入"好"的 K,V
```

- 新 token 的 K、V 只由它自己算出来，算完追加进 cache 即可，不需要读旧数据。
- 真正要读旧数据的是新 token 的 **Q**：它要和 cache 里所有的 K 相乘、做 softmax，再乘所有的 V，得到这个新 token 的输出。
- FFN 是逐行独立的，只需要算新进来的行。

**两个阶段在 kernel 层面的区别：**

| | prefill | decode |
|---|---|---|
| 一步里每张卡的行数 | 几千到上万（整段 prompt） | 每个请求 1 行；几十到几百个请求一起算 |
| GEMM 形状举例 | [4096, 5120] × [5120, N] | [128, 5120] × [5120, N] |
| 每读一次权重能用几次 | 几千次 → 计算密集 | 几百次 → 主要时间花在读权重上，访存密集 |
| 用户感受到的指标 | TTFT（首个 token 多久出来） | TPOT（之后每个 token 的间隔） |

**对应到例子层**：R = 4096 属于 prefill 的规模。"之前已有 32768 个 token 在 KV cache 里"是多轮对话的常态：前面几轮的内容已经缓存，这一步只 prefill 新增的部分。

---

## 3. MoE：专家、路由、共享专家

**MoE 把一个 FFN 换成很多个小 FFN（"专家"），每个 token 只去其中几个。** V4.1 有 384 个路由专家，每个 token 选 6 个，另外还有 1 个所有 token 都要过的共享专家。

```
x [T,5120]
  ├──► 共享专家：一个普通 FFN，所有 token 都要过 ──────────────────► s [T,5120]
  └──► router：GEMM [T,5120]×[5120,384] → 分数 [T,384]
         → top-k：每行挑出分数最高的 6 个专家和 6 个权重
         → 按专家把行分组：每个专家只拿到选了它的那些行
         → 每个专家（小 FFN）算自己那组行
         → 每个 token 把自己的 6 个结果按权重相加 ──────────────────► r [T,5120]
输出 y = r + s
```

**为什么这样设计**：模型的总参数量变大了（384 个专家的参数都在），但每个 token 的计算量只相当于 6 个小专家加 1 个共享专家。

**从 kernel 的角度看：**

| 步骤 | 做什么 | 形状 |
|---|---|---|
| router GEMM | 给每行的 384 个专家打分 | [T,5120] × [5120,384] → [T,384] |
| top-k | 每行选 6 个专家和对应权重 | ids [T,6]、weights [T,6] |
| 分组 | 把 6T 行按专家重新排列 | 6T 行，分成 384 组 |
| grouped GEMM | 每个专家用自己的权重，算自己那组行 | [该组行数, 5120] × [5120, 2I] … |
| 加权求和 | 每个 token 的 6 个结果乘权重后相加，再加上共享专家的输出 | → [T,5120] |

- 每个专家平均只分到 6T / 384 = T / 64 行（T = 4096 时约 64 行），而且各组行数不一样。这是 grouped GEMM 的典型形状：每组行少，组与组之间不均匀。
- **共享专家不依赖 router 的结果**：同一个 x，一份进共享专家，一份进路由，最后在求和处汇合。这是模型里一个原生的"分叉点"，两支可以同时跑。ATOM 在每卡行数较少时（不超过约 1000 行）确实会把共享专家放到另一条 stream 上并行。

**对应到例子层**：④a 是共享专家；④b 是 router + top-k；⑤ MegaMoE 负责分组、grouped GEMM 和加权求和，而且专家分布在不同的卡上（下一节）。

---

## 4. EP：dispatch 与 combine

**EP（专家并行）把专家分给不同的卡。** 在例子部署（EP4）里，384 个专家平分到 4 张卡上：卡 c 放专家 96c 到 96c+95。

token 在自己的卡上算完 attention 以后，它选中的专家大多在别的卡上，所以要先送过去，算完再送回来：

```
卡0 上的 token 选了专家 3、50（在卡0）、120（在卡1）、200（在卡2）、300、350（在卡3）

dispatch（发出去）：卡0 ──这一行──► 卡1、卡2、卡3
计算：            每张卡用自己的 96 个专家，算从 4 张卡收来的所有行（包括本卡的）
combine（送回来）：卡1、卡2、卡3 ──各专家的结果──► 卡0
卡0 汇总：         y = Σ 权重 × 结果 + 共享专家的输出
```

**为什么用 EP，而不是每张卡都放全部 384 个专家：**
1. 省显存。
2. 每个专家能攒到 4 张卡的 token，行数是只算本卡时的 4 倍，GEMM 更大，读一次权重的复用更多。
- 也不像 TP 那样把每个专家切开：专家本来就小，切开以后 GEMM 更小，还要多做一次 AllReduce。EP 搬的是 token，不是切权重。

**数据量**（例子层，均匀路由）：每个 token 的 6 个专家里，平均约 4.5 个在别的卡上（6 × 3/4）。
- dispatch 发出的每一份是 fp4 格式的一行，约 2.8 KB；
- combine 送回的每一份是 bf16 格式的结果，约 10 KB，接近 dispatch 的 4 倍。

R = 4096 时，每张卡每层大约要发出 dispatch 52 MB、combine 189 MB。

**MegaMoE 的四个 kernel**（例子层的 ⑤，R = 4096 实测）：

| kernel | 做什么 | 实测 µs |
|---|---|---|
| plan | 算出每一行发到哪张卡、落在对方缓冲区的哪个位置；4 张卡交换行数统计 | 约 20 |
| S1F | dispatch 和 GEMM1 合成一个常驻 kernel：512 个 CTA 里，前 64 个先把行发给对端，其余的等对应的行到了就算 GEMM1 | 198 |
| GEMM2 + scatter | 算 GEMM2，算出一行就直接写回这个 token 所在的卡（combine 的发送） | 152 |
| combine sync + reduce | 等 4 张卡都写完；每个 token 把 6 个结果按权重相加，再加上共享专家的输出 | 36 |

（CTA 指一个 workgroup，即一个线程块。）

可以看到，**通信是在计算 kernel 内部完成的**，和计算重叠在一起，并没有单独的"通信 kernel"。

---

## 5. 集合通信

用 4 张卡对比四种常见的集合通信，每个方框是一张卡上的数据：

```
AllReduce     各卡[a_i]           → 每卡都是 [a0+a1+a2+a3]
AllGather     各卡[b_i]           → 每卡都是 [b0 b1 b2 b3]
ReduceScatter 卡i[c_i0..c_i3]      → 卡j 拿到 c_0j+c_1j+c_2j+c_3j
All-to-All    卡i[d_i0..d_i3]      → 卡j 拿到 [d_0j d_1j d_2j d_3j]（相当于转置）
```

| 通信 | 用在哪 |
|---|---|
| AllReduce | TP：一个 GEMM 按 K 维切到 4 张卡，每张卡算出 [T, N] 的部分和，加起来合并。AllReduce = ReduceScatter + AllGather |
| AllGather / ReduceScatter | MoE 的另一种做法（attention 用 DP、专家用 TP 切开）：先把所有卡的 token 收齐，每张卡用自己那一片权重计算，再把部分和加起来分回去 |
| All-to-All | EP 的 dispatch 和 combine：每张卡只把需要的行发给需要它的卡，发给不同卡的是不同的数据。如果改用 AllGather，每张卡会收到全部行，其中约 3/4 用不上 |

**拷贝引擎（SDMA）**：GPU 上专门搬数据的硬件，不占 CU，但它只会搬，不会做加法。
- 不需要相加的通信（AllGather、All-to-All）可以完全交给它，这叫"零 CU 通信"。
- AllReduce、ReduceScatter 需要相加，加法总要有 CU 来算。

---

## 6. 线上部署方式 DEP4

例子部署的启动参数是 `-tp 4 --enable-expert-parallel --enable-dp-attention`。名字里虽然有 tp 4，但 ATOM 实际上是：**attention 用 DP，MoE 用 EP**，合称 DEP4。

```
              卡0           卡1           卡2           卡3
请求          请求组 A      请求组 B      请求组 C      请求组 D     ← DP：每张卡负责不同的请求
attention     只算 A        只算 B        只算 C        只算 D       ← 各算各的，不跨卡通信
MoE           ◄──────────── dispatch / combine（All-to-All）────────►  ← EP：每卡 96 个专家
              专家 0–95     专家 96–191   专家 192–287  专家 288–383
```

**为什么 attention 用 DP：**
- 每张卡存一份完整的 attention 权重，只算自己那批请求，attention 之后不需要 AllReduce。
- KV cache 也只存自己那批请求的。V4.1 只有 1 个 KV 头，没法像多头那样按头切到 4 张卡上；如果用 TP，每张卡都得存一份完整的 KV cache。

**由此带来的三个性质：**
1. **一层里只有 MoE 有跨卡通信**，attention 里没有。
2. **4 张卡锁步**：dispatch 和 combine 都要等所有卡到齐。哪怕某张卡这一步只有 100 行、别的卡有 4096 行，它也得等别的卡。最慢的那张卡决定整体速度。
3. **没有活的卡也得陪跑**：某张卡这一步没有 token，也要带着空数据参与 dispatch 和 combine，否则其他卡会一直等下去。

---

## 7. 推理服务：批处理与 PD 分离

**连续批处理**：模型每跑一次前向叫"一步"，一步里会把很多请求的行拼在一起算：
- 在 prefill 的请求贡献它 prompt 的一段；
- 在 decode 的请求每个贡献 1 行。V4.1 开了投机解码，一次多猜 5 个 token，所以每个请求是 6 行。

每一步结束后，有请求结束离开，有新请求加入。

**并发**（例如 c512）：整套部署里同时在跑的请求数。DEP4 下每张卡平均分到 128 个，decode 时每张卡一步约 128 × 6 = 768 行。

**合并部署的问题：prefill 和 decode 会互相干扰。** 同一张卡同一时刻只能执行一步。一个很长的 prefill 步把 GPU 占住的时候，这张卡上所有在 decode 的请求都停着不出 token：

```
[decode][decode][decode][======== 很长的 prefill 步 ========][decode][decode]
                         └ 这段时间里，这张卡上所有 decode 请求都在等
```

ATOM 用"prefill 延迟器"来缓解：
- 新到的 prefill 先攒着，攒到值得跑一次了再放行；
- 放行时所有卡一起进入 prefill，因为 MoE 要锁步；
- 线上 recipe 用的是自适应规则（`ATOM_PREFILL_ADMIT=adaptive`），按代价估算决定什么时候放行。另有一个固定间隔模式 `ATOM_PREFILL_DECODE_INTERVAL`：每次 prefill 之后至少保护若干步 decode。

**PD 分离：把 prefill 和 decode 放到不同的机器上。**

```
请求 ─► P 节点（prefill）：只算 prompt，产出 KV cache 和第一个 token
          │  KV cache 通过网络传过去
          ▼
        D 节点（decode）：拿到 KV cache 后，一个 token 一个 token 地往外生成
```

- **P** = Prefill，**D** = Decode。
- **好处**：两边互不干扰，各自按自己的特点选并行方式。
- **代价**：KV cache 必须从 P 传到 D。没有它，D 上 decode 的 attention 就没法算。
- 例子模型有一套 PD 部署叫 P8D16：P 是 2 个 tray（每个 tray 4 卡，跑 DEP4），共 8 卡；D 是 4 个 tray 连起来跑 EP16，共 16 卡。

**对应到例子层**：在合并部署里，例子层只出现在 prefill 步；在 P 节点上，所有时间都在跑它。

---

## 8. stream、event、graph

**stream：GPU 上的工作队列。**
- 同一条 stream 里的 kernel 严格按顺序执行。
- 不同 stream 上的 kernel 可以同时执行，这时它们共用这张卡的 256 个 CU。

**event：stream 之间的同步标记。** 在 stream A 里记一个 event，stream B 可以等它：B 的后续 kernel 要等 A 执行到这个位置才能开始。这个等待由硬件队列完成，不占 CU。

```
CPU：            launch A ─ launch B ─ launch C ─ launch Y ...   每次 launch 要几 µs 的 CPU 时间
stream 0（计算）：[A][B][C] ...                                  严格先后
stream 1（通信）：      [X] ....... [Y]                          可以和 stream 0 同时跑，共用 CU
event：stream 0 在 B 之后记一个 event，stream 1 的 Y 等它到了才开始
```

**CPU 下发开销**：每个 kernel 都要 CPU 调用一次 launch 才会进入队列。如果 CPU 下发得比 GPU 执行还慢，GPU 就会空等。
- 实测：例子层在 eager 模式下，CPU 下发一层要约 2 ms，比 R ≤ 6144 时 GPU 执行一层的时间还长。

**graph：把一串 launch 录下来，之后一次重放。**
- 先把固定的一串 kernel 录成一个 graph，之后一次调用就能全部重放，CPU 开销几乎为零。
- 前提是形状和缓冲区地址都固定。所以 ATOM 把 prefill 的 token 数补齐到 256、512 … 6144 这几档（`ATOM_TOKEN_GRAPH_SIZES`），每档录一个 graph，超过 6144 就走 eager；decode 也按 batch 大小分档补齐。

**硬件队列**：stream 最终映射到有限的几个硬件队列上，默认 4 个（`GPU_MAX_HW_QUEUES`）。两条 stream 落在同一个硬件队列上，就会互相排队。

**CU 争抢**：两条 stream 同时跑时，两边的 kernel 会抢 CU。
- 实测（4 × MI455X）：AllGather（每卡 14.5 MB）和 FP8 GEMM 同时跑，RCCL 的 AllGather 占了 256 个 WG，把 GEMM 拖慢了 2–3.5 倍。
- 换成 SDMA 搬运后，CU 留给了 GEMM，GEMM 只慢 1–7%。剩下这点变慢，是因为 SDMA 和 GEMM 仍然共用显存带宽。
- 反过来也会出问题：一个占满所有 CU 的常驻 kernel（比如例子层的 S1F）在跑时，另一条 stream 上哪怕只要 1 个 WG 的小 kernel，也要等它释放 CU 才能启动。

---

## 9. 速查：概念对应到例子层的位置

```
[① mHC][② attention][③ mHC][④a 共享专家][④b router+top-k][⑤ MegaMoE: plan → S1F(dispatch+GEMM1) → GEMM2+scatter(combine 发送) → combine 收尾]
  §1     §1 §2         §1     §3            §3               §4（EP）、§5（All-to-All）
```

- 整层都在一条 stream 上依次执行（§8）。
- attention 不跨卡通信，MoE 4 卡锁步（§6）。
- R 是 prefill 一步里每张卡的行数（§2、§7）。

| 术语 | 一句话解释 |
|---|---|
| token | 文字切出的小单位，对应矩阵的一行 |
| hidden size | 每个 token 一行有多少个数（V4.1 是 5120） |
| prefill / decode | 处理整段 prompt / 每步生成一个 token |
| KV cache | 存下每个 token 每层的 K、V，供后续 token 的 attention 读取 |
| 专家 / router / top-k | MoE 里的小 FFN / 给专家打分的 GEMM / 每个 token 选分数最高的 k 个专家 |
| 共享专家 | 所有 token 都要过的专家，不依赖 router |
| TP / DP / EP | 切权重 / 切请求 / 切专家 |
| dispatch / combine | 把 token 发到专家所在的卡 / 把结果发回来并加权求和 |
| DEP4 | attention 用 DP、MoE 用 EP 的 4 卡部署 |
| PD 分离 | prefill 和 decode 放在不同机器上，KV cache 从 P 传到 D |
| SDMA | GPU 上的拷贝引擎，搬数据不占 CU，但不会做加法 |
| stream / event / graph | GPU 工作队列 / 队列之间的同步标记 / 录下来一次重放的一串 kernel |
| ATOM / aiter / mori / MegaMoE | AMD 的推理框架 / 算子库 / 通信库 / aiter 在 gfx1250 上的融合 MoE 实现 |
