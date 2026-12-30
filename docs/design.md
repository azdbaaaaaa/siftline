# Siftline：开源云端 LLM 智能路由算法设计

日期：2026-12-30（最近更新）

> **维护约定**：本文档是 Siftline 唯一的完整设计方案。任何改变算法行为、接口、评测结果或路线图的代码改动，必须在同一次提交中更新本文档的对应章节，不允许"代码先改、文档后补"。README 只做导读和快速上手，算法细节一律以本文档为准；两者冲突时以本文档为准并修正 README。
>
> | 改动类型 | 必须同步的章节 |
> | --- | --- |
> | 评分公式、归一化、权重预设 | 4 章、4.5 节示例、对应单元测试 |
> | 新增或修改预测器 | 5 章、9 章实施顺序、13 章路线图 |
> | `Config`、`Option`、导出结构体 | 2 章、8.1 节兼容性 |
> | 评测数据、基线、结果 | 7 章、README 的结果表 |
> | 方向性决策（做 / 不做 / 换路线） | 14 章决策记录 |
> | 任务完成、优先级调整、版本号变化 | 9 章实施顺序、13 章路线图、README 的"What comes next" |
>
> 第 13 章路线图和第 14 章决策记录是"活"的：任务完成即更新状态，判断改变即追加记录，不删旧记录。

命名：sift（筛、逐项细查）+ line（链路、排序）。对应算法的两层结构：L1 硬约束先做“筛”，一票否决，不产生分数；L2 四因子加权做“评”，输出可解释的候选排序。sift 在英文中兼有“细查证据”的含义，与算法强调的可解释、可审计、可回放一致。中文可称“筛线”。

仓库定位：一个可嵌入的 Go 库，为每条已到达云端的请求从候选模型中选出一个模型。它不包含网关、协议适配和供应商故障切换，只负责“给定请求和模型池，该用哪个模型”这一步决策，输出排序和理由。网关或 Agent 框架把它作为库引用，用自己的方式执行调用。

本仓库只做云端路由。端侧“请求在本地处理还是上云”的判断是另一个算法，运行在设备上，输出“本地处理”或“交给云端路由器”。两者是上下游关系：

```
端侧算法（设备上，独立仓库）──判断──► 本地处理
                                └──► 上云 ──► 本算法（云端路由器）──► 选模型
```

本算法的输入是已经决定上云的请求，模型池里的模型部署在企业域内或公有云。

## 1. 目标与边界

### 1.1 要解决的问题

一个模型池里有多个模型，价格、延迟和能力各不相同。全用最强模型浪费成本，全用最便宜模型损失质量。路由算法要为每条请求选出一个模型，使得在满足硬约束的前提下，质量、成本、延迟和负载的综合得分最高。

### 1.2 范围内

- 请求级选模：输入请求上下文和模型池，输出按得分排序的候选列表。
- 硬约束过滤：模态、上下文长度、工具调用、隐私等级、可用性。
- 软评分：质量预测、成本、延迟、运行状态、会话亲和，归一化后融合为一个得分。
- 质量预测器的插件式演进：静态能力表、相似度加权 Elo、双塔模型，三者接口相同。
- 离线评测：复用公开数据集，对比最佳单模型基线，输出质量-成本 Pareto 曲线。
- 结果反馈：记录每次决策的输入、得分和实际结果，供校准和重训使用。
- 隐私分级决定请求能否出企业域，这是本算法对端云协同的唯一参与点。

### 1.3 范围外

- 网关职责：鉴权、限流、协议转换、供应商选择与故障切换。
- 端侧决策：请求是否在本地处理、设备状态判断、离线降级。这些由端侧算法负责。
- 级联调用、多模型投票、Agent 子任务拆分。算法库只输出排序，调用方可以按排序实现级联。
- 模型推理本身和模型能力评估。模型能力数据由调用方或离线任务提供。

### 1.4 与现有方案的关系

| 方案 | 做了什么 | 本仓库不照搬的原因 |
| --- | --- | --- |
| RouteLLM | 固定强弱两模型，预测强模型获胜概率 | 只解决质量预测一维，且限定二选一 |
| RouterDC / EmbedLLM | 学习 query 与 model 的表示，多模型选模 | 只解决质量预测一维，需要训练数据 |
| vLLM semantic-router `multi_factor` | 硬约束 + 质量/延迟/成本/负载线性加权 | 质量分按模型和推理强度查证据表，不按请求内容变化 |
| ulab-uiuc/LLMRouter | 统一 16 种路由器的数据接口和评测 | 是 Python 研究库，Go 场景不可直接嵌入 |

本仓库的组合方式：采用 vLLM 的多因子加权骨架，把其中静态质量分替换为可插拔的质量预测器，预测器从论文算法中选，并加入乘性因子处理会话亲和。

## 2. 核心接口

### 2.1 数据结构

```go
// Modality 是模态位掩码，text 固定为 1。
type Modality uint8

const (
	ModalityText  Modality = 1 << iota
	ModalityImage
	ModalityAudio
	ModalityVideo
)

// Message 是对话历史中的一条消息。Content 可以是文本或多模态内容的序列化结果。
type Message struct {
	Role    string
	Content string
}

// Tool 是请求携带的工具定义。Name 和 Description 用于任务类型判定。
type Tool struct {
	Name        string
	Description string
	Parameters  json.RawMessage
}

// Request 是一条待路由的请求。调用方填写它能确定的字段，其余留零值。
// Modality 为 0 时在 L1 入口处按 ModalityText 处理。
// PrivacyLevel 为 0 时允许公有云模型，≥ 1 时只允许域内模型，见 6.2 节。
type Request struct {
	ID              string
	SessionID       string
	Messages        []Message
	Tools           []Tool
	TaskType        string
	Modality        Modality
	ContextTokens   int
	PrivacyLevel    int
	ReasoningEffort string
	Metadata        map[string]string
}

// Model 是模型池中的一个候选。
type Model struct {
	ID             string
	Provider       string
	ContextWindow  int
	Modalities     Modality
	SupportsTools  bool
	Pricing        Pricing
	Capabilities   map[string]float64
	Deployment     Deployment
	MaxOutputTokens int
	MaxInflight    int
}

type Pricing struct {
	InputPerMTok    float64
	OutputPerMTok   float64
	Currency        string
}

// Deployment 是模型的部署位置。端侧模型不进入云端路由器的模型池。
type Deployment int

const (
	DeploymentOnPrem Deployment = iota
	DeploymentCloud
)

// Router 是算法库的入口。实现必须并发安全。
type Router interface {
	Route(ctx context.Context, req *Request, pool []*Model, opts ...Option) (*Decision, error)
}

// Decision 是一次路由的结果。Candidates 按得分从高到低排列，包含被过滤掉的候选及原因。
type Decision struct {
	Selected   *Candidate
	Candidates []Candidate
	Trace      Trace
}

type Candidate struct {
	Model   *Model
	Score   float64
	Factors FactorScores
	Eligible bool
	Reason  string
}

// FactorScores 保存每个因子的原始值和归一化值，用于解释和离线分析。
type FactorScores struct {
	Quality  FactorValue
	Cost     FactorValue
	Latency  FactorValue
	Load     FactorValue
	Affinity FactorValue
}

type FactorValue struct {
	Raw        float64
	Normalized float64
	Source     string
}

// Trace 记录决策过程中的中间状态，用于审计和复现。
type Trace struct {
	HardConstraints []ConstraintResult
	Predictor       string
	Weights         Weights
	Objective       string
}

// ConstraintResult 记录一条约束对一个候选的判断。
type ConstraintResult struct {
	Model     string
	Constraint string
	Passed    bool
	Reason    string
}

// ErrNoCandidate 在 L1 过滤后候选集为空时返回。Decision 仍带全部过滤原因。
var ErrNoCandidate = errors.New("siftline: no eligible candidate")

// QualityPredictor 为每个候选模型预测该请求的预期质量，输出范围 [0, 1]。
// 不同实现（静态表、Elo、双塔）共用此接口，Router 不关心具体算法。
type QualityPredictor interface {
	Name() string
	Predict(ctx context.Context, req *Request, candidates []*Model) (map[string]float64, error)
}

// Constraint 判断一个候选是否满足硬约束。返回 false 的候选不参与评分。
type Constraint interface {
	Name() string
	Check(req *Request, model *Model, runtime *RuntimeSnapshot) (bool, string)
}

// RuntimeSource 提供模型池的实时状态。实现可以来自 Prometheus、Redis 或进程内指标。
type RuntimeSource interface {
	Snapshot(ctx context.Context, modelIDs []string) (*RuntimeSnapshot, error)
}

type ModelState struct {
	Inflight        int
	P50LatencyMs    float64
	P95LatencyMs    float64
	ErrorRate       float64
	Available       bool
	CacheHitRatio   float64
	CollectedAt     time.Time
}

// NetworkState 描述企业出口网络状态，影响公有云模型的延迟归一化。
type NetworkState int

const (
	NetworkOnline   NetworkState = iota
	NetworkDegraded
)

type RuntimeSnapshot struct {
	ModelStates  map[string]ModelState
	NetworkState NetworkState
}

// SessionTurn 是会话上一轮的路由记录，用于会话亲和。
type SessionTurn struct {
	ModelID  string
	TaskType string
}

// SessionStore 返回某个会话上一轮的路由记录，用于会话亲和。
type SessionStore interface {
	LastTurn(ctx context.Context, sessionID string) (turn SessionTurn, ok bool, err error)
}

// TokenEstimator 在 Request.ContextTokens 为 0 时估算输入 token 数。
type TokenEstimator interface {
	Estimate(req *Request) (inputTokens int, err error)
}

// Embedder 为请求生成向量。仓库不绑定具体实现，由调用方注入。
type Embedder interface {
	Embed(ctx context.Context, text string) ([]float32, error)
}

// TaskClassifier 在 Request.TaskType 为空时推断任务类型。
type TaskClassifier interface {
	Classify(req *Request) (taskType string, confidence float64, err error)
}

// Evaluator 为一次调用结果给出 [0, 1] 的质量分，供 Recorder 回写。
type Evaluator interface {
	Evaluate(ctx context.Context, req *Request, output string) (quality float64, err error)
}
```

### 2.2 配置

```go
// Weights 是加性部分的权重。构造时归一化到和为 1，负值视为 0。
type Weights struct {
	Quality  float64
	Cost     float64
	Latency  float64
	Load     float64
}

// Objective 是一组预设权重。调用方也可以直接传 Weights。
type Objective string

const (
	ObjectiveBalanced Objective = "balanced"
	ObjectiveQuality  Objective = "quality"
	ObjectiveCost     Objective = "cost"
	ObjectiveSpeed    Objective = "speed"
)

// Config 是 Router 的完整配置。
type Config struct {
	Predictor           QualityPredictor
	Constraints         []Constraint
	Runtime             RuntimeSource
	SessionStore        SessionStore
	AffinityPenalty     float64        // 切换模型时的乘性惩罚，默认 0.85
	ExpectedOutputTokens int           // 成本估算用，默认 512
	TokenEstimator      TokenEstimator // ContextTokens 为 0 时使用
	QualityOnMissing    float64        // 所有候选质量分都缺失时的统一取值，默认 0.5
	CostExponent        float64        // 成本归一化指数 α，默认 0.5
}

type Option func(*Config)
```

### 2.3 输入校验

`New` 和 `Route` 在入口处拒绝以下输入，返回 `error` 而不是静默修正：

| 位置 | 检查 | 错误 |
| --- | --- | --- |
| `New` / `Route` | `AffinityPenalty` 不在 (0, 1]，或为 NaN/Inf | 配置错误 |
| `New` / `Route` | `QualityOnMissing` 不在 [0, 1]，或为 NaN | 配置错误 |
| `New` / `Route` | `Weights` 任一字段为 NaN/Inf | 配置错误 |
| `Route` | `pool` 中含 `nil` 元素 | `pool[i] is nil` |
| `Route` | `pool` 中有重复 `Model.ID` | `duplicate model id` |
| `Route` | 任一 `Model.Pricing` 为负 | `negative pricing` |
| `Route` | `ctx` 已取消 | 原样返回 `ctx.Err()` |

`Weights` 的负值不报错，构造时按 0 处理后再归一化。

## 3. 决策流程

路由分为三层，顺序固定。上一层的结果是下一层的输入，任一层的异常都有明确的兜底行为。

```
请求 req, 模型池 pool
   │
   ▼
L1 硬约束过滤  ──►  候选集 C。为空时按 3.4 节兜底。
   │
   ▼
L2 软评分      ──►  对每个 m ∈ C 计算 score(m | req)，按得分排序。
   │
   ▼
L3 输出与反馈  ──►  返回 Decision；调用方执行后回写 Outcome，供校准与重训。
```

### 3.1 L1：硬约束过滤

硬约束只做通过或不通过的判断，不产生分数。内置约束如下，调用方可以用 `Constraint` 接口追加。

| 约束 | 判断条件 | 不通过时的 Reason |
| --- | --- | --- |
| `modality` | `req.Modality` 为 0 时先置为 `ModalityText`，再判断 `req.Modality &^ model.Modalities == 0` | `modality_unsupported` |
| `context_window` | `estimatedInputTokens + MaxOutputTokens ≤ model.ContextWindow` | `context_exceeded` |
| `tools` | `len(req.Tools) > 0` 时要求 `model.SupportsTools` | `tools_unsupported` |
| `privacy` | 按 6.2 节分级表：`PrivacyLevel ≥ 1` 时排除 `DeploymentCloud` | `privacy_blocked` |
| `availability` | `RuntimeSource.Snapshot` 成功时：`Available == false` 或 `ErrorRate > 0.5`；Snapshot 报错时跳过本约束 | `unavailable` |

约束按上表顺序执行，任一不通过即停止，`Reason` 记录第一条不通过的约束名。`Trace.HardConstraints` 保存所有候选的所有约束结果，便于排查“为什么模型 X 没被选中”。

Snapshot 报错时跳过 `availability` 约束而不是把全部候选视为不可用，是因为运行时状态源故障不应导致路由整体失败；此时 L2 的负载和延迟分按 3.4 节取 0.5，`Source` 标记为 `missing`。

### 3.2 L2：软评分

对候选集 C 中的每个模型 m，计算：

```
score(m | req) = G(m | req) × A(m | req, C)
```

- `A` 是加性部分，由质量、成本、延迟、负载四个因子加权求和，取值范围 [0, 1]。
- `G` 是乘性部分，由会话亲和等“一票否决或明显惩罚”的因子相乘，取值范围 [0, 1]，缺省为 1。

两者分开的原因：加性因子之间可以互相补偿（贵一点但质量高是合理的），乘性因子不应该被补偿（换了模型丢掉上下文，不能用“便宜”来抵消）。

### 3.3 L3：输出与反馈

`Decision.Candidates` 包含模型池中的全部模型，按得分降序，被过滤的候选排在最后并标记 `Eligible = false`。调用方拿到 `Selected` 执行调用，调用完成后通过 `Recorder` 回写结果：

```go
type Outcome struct {
	RequestID     string
	ModelID       string
	ActualQuality float64   // 由调用方的评估器给出，[0, 1]
	ActualCost    float64
	ActualLatencyMs float64
	Success       bool
}

type Recorder interface {
	Record(ctx context.Context, decision *Decision, outcome *Outcome) error
}
```

`Recorder` 的默认实现 `MemoryRecorder` 是进程内环形缓冲。它额外提供 `RecordWith`，和 `Record` 的区别只在是否保留请求：

```go
type Record struct {
	Decision *Decision
	Outcome  *Outcome
	Request  *Request   // 仅 RecordWith 填充，深拷贝
}

func (r *MemoryRecorder) RecordWith(ctx context.Context, d *Decision, o *Outcome, req *Request) error
```

`Record` 不保留请求，所以请求内容不会随决策记录被持久化，这是默认行为。需要从记录推导成对胜负（5.2 节的 `BattlesFromRecords`）或重训预测器时，调用方显式用 `RecordWith` 传入请求，记录保存的是深拷贝，调用方之后修改请求不影响记录。生产环境可以换成写 PostgreSQL 的实现（13.1 节第 3 项），实现 `Recorder` 接口时同样应当把"是否保留请求"做成显式选择。回写的数据包含当时的 `FactorScores`，其中 `Factors["quality"].Raw` 是预测器的原始输出，与 `Outcome.ActualQuality` 配对后是校准和重训的数据来源。

### 3.4 兜底行为

| 情形 | 行为 |
| --- | --- |
| L1 后候选集为空 | 返回 `ErrNoCandidate`，`Decision.Candidates` 仍带全部过滤原因 |
| 质量预测器报错 | 该候选的质量因子不参与评分，其余因子的权重按比例重新归一化，`Source` 标记为 `fallback`。所有候选都缺失时才退化为 `QualityOnMissing = 0.5` |
| 运行时状态取不到 | 该候选的负载和延迟因子不参与评分，其余因子权重重新归一化，`Source` 标记为 `missing`。所有候选都缺失时负载和延迟分取 0.5 |
| 候选集只有 1 个模型 | 跳过评分直接返回，`Score = 1`，`Reason = single_candidate` |
| 所有候选得分相同 | 按成本升序选最便宜的，`Reason = tie_break_cost` |

“因子不参与、权重重新归一化”的规则：若候选 m 有因子集合 F 缺失，则 `A(m) = Σ_{j ∉ F} w_j · n_j(m) / Σ_{j ∉ F} w_j`。这样缺失数据的模型不会因为取了默认值而被系统性高估或低估。当所有候选在同一因子上都缺失时，该因子对所有候选无区分度，直接取 0.5 即可。

## 4. 评分公式

v0.1 使用 4 个加性因子和 1 个乘性因子。为什么是这 5 个而不是更多，哪些信号被合并了，哪些信号刻意没有用，见第 12 节。

### 4.1 加性部分

```
A(m | req, C) = w_q · q̂(m | req) + w_c · n_cost(m | req, C) + w_l · n_lat(m, C) + w_load · n_load(m, C)
```

权重 `w_*` 非负且和为 1。四个归一化因子都在 [0, 1]，且都是“越大越好”。

### 4.2 乘性部分

```
G(m | req) = g_affinity(m | req)
```

| 因子 | 取值 | 说明 |
| --- | --- | --- |
| `g_affinity` | 会话上一轮用的是 m，或任务类型与上一轮不同：1.0；不是 m：`AffinityPenalty`（默认 0.85）；新会话：1.0 | 换模型意味着丢失服务端 KV cache 和对话风格一致性。任务切换时上一轮的上下文价值降低，不惩罚换模型。`turn.TaskType` 为空时视为任务类型相同，只按上一轮模型是否为 m 判断 |

v0.1 只有这一个乘性因子。隐私、模态等硬约束放在 L1，不在这里用接近 0 的权重模拟。后续版本可能增加缓存命中、区域亲和等乘性因子，见第 12 节。

### 4.3 归一化函数

每个因子先把原始值映射到 [0, 1]，再进入加权。归一化函数分两类：**有界压缩函数**用于有天然上界或希望压制极端值的信号；**候选集内相对归一化**用于只有相对意义的信号。

#### 4.3.1 质量预测 q̂

预测器直接输出 [0, 1]，不再二次归一化。预测器自身的输出校准见 5.4 节。

#### 4.3.2 成本

原始成本按 token 估算：

```
cost(m | req) = inTokens · Pricing.InputPerMTok / 1e6 + outTokens · Pricing.OutputPerMTok / 1e6
```

`inTokens` 取 `req.ContextTokens`，为 0 时由 `TokenEstimator` 估算；`outTokens` 取 `Config.ExpectedOutputTokens`。价格使用线性压缩，以候选集中的最低成本为基准：

```
n_cost(m, C) = min(1, (cost_min(C) / cost(m)) ^ α)   当 cost(m) > 0
             = 1                                       当 cost(m) == 0
```

`α` 是 `Config.CostExponent`，默认 0.5。

`cost_min(C)` 是候选集中最小的非零成本。所有候选成本都为 0 时，全部 `n_cost = 1`。`Config` 构造时校验所有 `Pricing` 字段非负，负值返回错误。

缓存折扣价格 v0.1 不计入，见 12.1 节。

选择比值而不是 min-max 的原因：min-max 在候选集只有两个模型且价格接近时会把差异放大到 0 和 1，而比值法保持“越便宜越高”的稳定语义。指数 α 控制曲线陡峭程度：α = 1 时贵一倍得 0.5，α = 0.5 时贵一倍得 0.71、贵 60 倍得 0.12。默认 0.5 是在 RouterBench 上评测得出的：11 个模型价格相差 60 倍，α = 1 会把所有非最便宜模型压到 0.02 以下，质量优势无法补偿。

#### 4.3.3 延迟

延迟使用有界压缩函数，形式参考 scooper 新闻排序中的时间衰减因子：

```
n_lat(m, C) = 1 / (1 + (lat(m) / lat_ref(C))^k)
```

- `lat(m)` 取 `P95LatencyMs`，缺失时取 `P50LatencyMs`，再缺失按 3.4 节处理。
- `lat_ref(C)` 取候选集中 `lat(m)` 的中位数，保证归一化结果对候选集的整体快慢不敏感，只反映相对差异。
- `lat_ref(C) == 0` 时所有候选 `n_lat = 1`。
- `k` 控制曲线陡峭程度，默认 2。`k` 越大，比中位数慢的模型惩罚越重。

这个函数把中位数模型锚定在 0.5：比它快 2 倍得 0.8，慢 2 倍得 0.2。在 `speed` 预设下（`w_l = 0.55`），中位数模型仅延迟一项就比快 2 倍的模型少约 0.17 分，这是有意的：速度优先时中位数不够快。

#### 4.3.4 负载

负载是运行状态的综合指标，先合成一个 [0, ∞) 的原始值，再做候选集内 min-max 反转：

```
load_raw(m) = inflight(m) / max_inflight(m) + error_rate(m)
n_load(m, C) = 1 - (load_raw(m) - min) / (max - min)      当 max > min
             = 0.5                                           当 max == min
```

`max_inflight(m)` 取 `model.MaxInflight`，为 0 时取候选集中的最大 `inflight`。min-max 反转的性质是候选集中最忙的模型必得 0、最闲的必得 1，即使它们的实际负载差距很小。这是有意为之：负载因子只用来区分相对忙碌程度，绝对负载由 L1 的 `availability` 约束处理。

`CacheHitRatio` 暂不进入负载，作为会话亲和的参考数据记录在 `FactorScores` 中。

### 4.4 权重预设

| Objective | w_q | w_c | w_l | w_load |
| --- | --- | --- | --- | --- |
| `balanced` | 0.40 | 0.20 | 0.25 | 0.15 |
| `quality` | 0.75 | 0.05 | 0.10 | 0.10 |
| `cost` | 0.20 | 0.60 | 0.10 | 0.10 |
| `speed` | 0.25 | 0.10 | 0.55 | 0.10 |

这组数值是初始值，需要用 7.3 节的离线评测调整。开源仓库发布前应给出每个预设对应的 Pareto 曲线。

### 4.5 完整计算示例

候选集 C = {A, B, C}，Objective = balanced，会话上一轮使用 B，`AffinityPenalty = 0.85`。

| 模型 | q̂ | cost ($/1k tok) | P95 (ms) | inflight/max | error | g_affinity |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.90 | 0.030 | 1200 | 0.3 | 0.01 | 0.85 |
| B | 0.82 | 0.010 | 800 | 0.6 | 0.02 | 1.00 |
| C | 0.70 | 0.004 | 500 | 0.2 | 0.00 | 0.85 |

归一化：

- `n_cost`：min = 0.004，α = 0.5，A = (0.004/0.030)^0.5 = 0.365，B = (0.004/0.010)^0.5 = 0.632，C = 1.000
- `n_lat`：lat_ref = 800，A = 1/(1+(1.5)²) = 0.308，B = 0.500，C = 1/(1+(0.625)²) = 0.719
- `load_raw`：A = 0.31，B = 0.62，C = 0.20；min = 0.20，max = 0.62；`n_load`：A = 0.738，B = 0.000，C = 1.000

加性部分 A(m)：

- A：0.4×0.90 + 0.2×0.365 + 0.25×0.308 + 0.15×0.738 = 0.360 + 0.073 + 0.077 + 0.111 = 0.621
- B：0.4×0.82 + 0.2×0.632 + 0.25×0.500 + 0.15×0.000 = 0.328 + 0.126 + 0.125 + 0.000 = 0.579
- C：0.4×0.70 + 0.2×1.000 + 0.25×0.719 + 0.15×1.000 = 0.280 + 0.200 + 0.180 + 0.150 = 0.810

最终得分：

- A：0.85 × 0.621 = 0.528
- B：1.00 × 0.579 = 0.579
- C：0.85 × 0.810 = 0.688

选择 C。这个例子说明三点：C 虽然质量预测最低，但成本和负载优势明显；B 的会话亲和让它超过 A；乘性因子在候选接近时能改变排序。

## 5. 质量预测器

质量预测器回答“模型 m 对请求 req 能答多好”，输出 [0, 1]。它是整个算法里唯一需要训练数据的部分，也是开源后最能体现差异化的部分。三种实现共用 `QualityPredictor` 接口，按数据积累程度逐级切换，外层评分公式不变。

### 5.1 阶段一：静态能力表 + 相似请求

冷启动时没有任何 (请求, 模型, 结果) 数据，只能依赖离线基准。

**输入**：调用方提供一张能力表 `Capabilities map[string]float64`，键是任务类型（如 `code`、`math`、`summary`、`chat`），值是归一化到 [0, 1] 的基准分。

**流程**：

1. 任务类型判定。`req.TaskType` 非空时直接使用；为空时用 `TaskClassifier` 推断，默认实现是基于关键词和结构的规则分类器，可替换为小模型分类器。
2. 查表得到 `base = model.Capabilities[taskType]`，缺失时取所有任务类型的均值，再缺失取 0.5。
3. 若有历史数据，用请求 embedding 找最近的 K 条历史请求，按相似度加权修正：

```
q̂(m | req) = α · base(m) + (1 - α) · Σ_i sim(req, x_i) · s_i(m) / Σ_i sim(req, x_i)
```

`s_i(m)` 是历史请求 `x_i` 在模型 m 上的实际得分。参数取值：

- `K = 32`。相似请求按 cosine 相似度取前 K 条，不足 K 条时用全部。
- `α = max(0.3, 1 - n / 500)`，`n` 是模型 m 上的历史记录数。前 500 条记录内以静态表为主，之后逐渐转向历史数据。
- `Σ_i sim(req, x_i) ≤ 0` 时（相似度全为 0 或负），跳过修正，直接 `q̂ = base(m)`。
- `sim` 使用 cosine 相似度，只取正值参与加权。

**参考**：Avengers 的聚类型路由（离线聚类 → 每个 cluster 统计模型得分 → 在线查表）是同一思想的简化版。

### 5.2 阶段二：相似度加权 Elo

积累了几百条成对偏好数据后（"对请求 x，模型 A 的回答比 B 好"），切换到相似度加权 Elo。

**训练数据**：`Battle{Text, Vector, TaskType, Winner, Loser}`。`BattlesFromRecords` 从 `MemoryRecorder` 的记录中推导：同一 `RequestID` 下，同一模型的多条记录（重试）只取最好的一条；一个模型 `Success=true`、另一个 `Success=false` 构成一条胜负；两者成功标志相同时，`ActualQuality` 差距 ≥ `minGap` 也构成一条胜负。记录需要携带请求才能得到任务类型和文本，这由 `MemoryRecorder.RecordWith` 显式完成，`Record` 不保留请求，避免请求全文随决策记录被持久化。

`BattlesFromRecords` 只填 `Text` 不填 `Vector`；`EloPredictor` 在第一次 `Predict` 时用 `Embedder` 为所有有文本的 Battle 补齐向量，之后缓存。

**拟合**：对每条胜负 (winner, loser, weight)，用 Bradley-Terry 模型做加权逻辑回归，得到每个模型的 rating（logit 尺度，均值固定为 0）：

```
maximize  Σ_i weight_i · log σ(R_winner_i − R_loser_i)  −  λ · Σ_m R_m²
```

梯度上升求解，L2 正则保证胜负图不连通时 rating 仍然有限。

**预测**：对当前请求 req，先算它和每条历史请求的 cosine 相似度作为**样本权重**，然后重新做一次加权拟合，得到请求相关的 rating `R_m(req)`。

**锚定**：rating 是相对量，只有差值有意义，不能直接当概率用。`EloPredictor.Anchor`（形状同 `Model.Capabilities`，键为模型 ID 和任务类型）提供每个模型在每个任务上的观测准确率，最终的 quality 是：

```
q̂(m | req) = Anchor[m][task] + Gain · (R_m(req) − R_m^global)
```

`Gain` 默认 0.25，与 sigmoid 在 0 处的斜率一致。这样设计的两个性质：

- 没有请求向量时 `R_m(req) = R_m^global`，`q̂ = Anchor[m][task]`，Elo **严格退化为静态能力表**，不会比阶段一更差。
- 有请求向量时，和当前题相似的历史胜负会把 rating 拉离全局值，产生比"每任务一个数"更细的排序。

`Anchor` 非空但缺少某个模型或某个任务时，回退顺序与 `StaticPredictor` 的能力表一致：先取该模型其他任务锚点的均值，再退回 0.5。只有 `Anchor` 整体为空时才退回 `σ(R_m)`，这时可以排序但绝对值集中在 0.5 附近，只适合比较相对强弱。

相似度为 0 或负的记录不参与拟合；参与拟合的记录少于 `MinBattles`（默认 10）时退回全局拟合。

这样做与 RouteLLM `sw_ranking` 的做法一致：相似度是拟合的样本权重，不是对全局 Elo 分做加权平均。若对所有历史请求拟合开销过大，可以按任务类型分桶，只对同桶内的记录做加权拟合；`EloPredictor` 已经按 `TaskType` 分桶。

**参考**：RouteLLM 的 `sw_ranking` 路由器。区别在于 RouteLLM 只在两个模型间做选择，本仓库对每个候选独立计算。

实现状态（v0.3）：`EloPredictor`、`Battle`、`BattlesFromRecords` 已实现并有测试。RouterBench 评测不含题目 embedding，Elo 在该评测上与静态表结果完全一致（见 7.5 节）；有 embedding 时的收益需要在真实部署数据上验证。

### 5.3 阶段三：双塔模型

数据量到上千条后，训练 query encoder 和 model embedding 的双塔模型：

```
q̂(m | req) = σ( MLP([E(req); P(m); E(req) ⊙ P(m)] ) )
```

`E(req)` 是请求 embedding（可以冻结，只训 P 和 MLP），`P(m)` 是可学习的模型向量。训练目标是让 `q̂` 逼近实际得分（回归）或成对偏好（对比学习）。

**参考**：RouterDC 的双对比学习、RouteLLM 的矩阵分解、EmbedLLM 的模型表示学习。本仓库的实现只做最小版本：冻结的 embedding + 可学习的 model embedding + 两层 MLP，训练代码用 Python 写在 `training/` 目录，导出权重为纯 Go 可读的 JSON，由 Go 侧加载推理。不引入 ONNX 运行时，以保持零第三方依赖。

### 5.4 校准

预测器的输出经常过于自信或过于保守。校准层放在预测器之后、评分之前，只做单调映射：

```
q̂_cal = 1 / (1 + exp(-(a · q̂ + b)))     （Platt scaling）
```

`a`、`b` 由离线任务用 `Recorder` 收集的 (q̂, y) 对做逻辑回归得到，按模型分桶。`y` 是二值化的质量结果：`ActualQuality ≥ 0.5` 记为 1，否则为 0。校准参数随模型池版本一起发布，`Trace.Predictor` 记录使用的校准版本。

数据不足 100 条时跳过校准，直接使用原始 `q̂`。

实现状态（v0.3）：`Calibration` 类型和 `FitCalibration` 已实现并有 Brier score 测试，但 `Router` 尚未接入校准步骤，`Config` 没有 `Calibration` 字段。接入前预测器输出直接进入评分。接入方案见 13.1 节第 1 项。

## 6. 部署位置与隐私分级

云端路由器的模型池有两类部署位置：企业域内（`DeploymentOnPrem`）和公有云（`DeploymentCloud`）。端侧模型不进入模型池，由端侧算法管理。本节说明这两类模型在延迟和隐私上的差异如何进入算法。

### 6.1 延迟构成

| 部署位置 | 延迟构成 | `P95LatencyMs` 的来源 |
| --- | --- | --- |
| OnPrem | 内网 RTT + 推理时间 | 网关上报 |
| Cloud | 出口 RTT + 排队 + 推理时间 | 网关上报 |

两类模型的延迟统一用 4.3.3 节的压缩函数归一化，不按部署位置区分。域内模型通常没有排队但算力有限，公有云模型排队波动大，两者用同一个中位数基准比较。

### 6.2 隐私分级

`PrivacyLevel` 的语义由调用方定义，本仓库只约定两档阈值：

| PrivacyLevel | 允许的部署位置 |
| --- | --- |
| 0 | OnPrem、Cloud |
| ≥ 1 | OnPrem |

调用方可以把“含客户姓名”或“含身份证号”映射为 1。约束在 L1 执行，不参与评分。这是本算法对端云协同的唯一参与点：请求一旦到达云端路由器，只能保证它不出企业域，不能保证它不离开设备。

### 6.3 出口网络状态

`RuntimeSnapshot.NetworkState` 取 `NetworkOnline` 或 `NetworkDegraded`。`NetworkDegraded` 时公有云模型的 `P95LatencyMs` 乘以 1.5 再进入归一化，不直接过滤。这样出口波动时公有云模型仍有被选中的可能，但会偏向域内模型。设备是否联网由端侧算法判断，不在本算法范围内。

## 7. 评测

### 7.1 数据

| 数据集 | 内容 | 用途 |
| --- | --- | --- |
| RouterBench | 8 个数据集 × 11 个模型的 (请求, 模型, 得分) | 离线评测阶段一、二 |
| LLMRouterBench | 21 个数据集 × 33 个模型，40 万条 | 离线评测阶段三，按难度分层 |
| 自采数据 | `Recorder` 回写的真实数据 | 校准和最终权重调整 |

公开数据集只包含公有云模型，没有企业域内模型。域内模型的评测数据需要自采，至少覆盖 3 类任务。

### 7.2 基线

| 基线 | 说明 |
| --- | --- |
| 最强单模型 | 模型池中基准分最高的模型，全部请求都发给它 |
| 最便宜单模型 | 全部请求发给价格最低的模型 |
| 静态质量表 | vLLM `multi_factor` 的简化版：质量分按任务类型查表，不随请求变化 |
| Oracle | 每题选最便宜的正确模型。读取标签，不可部署，只用作上界 |

随机基线未实现：在这个池子里它等于按均匀概率混合各单模型，结果可由单模型行推出，信息量低。

### 7.3 指标

| 指标 | 定义 | 目标 |
| --- | --- | --- |
| 平均质量 | 所有请求的实际得分均值 | 不低于最强单模型的 95% |
| 成本 | 总花费 / 请求数 | 低于最强单模型 |
| P95 延迟 | 决策 + 推理的端到端 P95 | 不高于最强单模型 |
| Pareto 面积 | 质量-成本曲线下面积 | 大于静态质量表基线 |
| 路由开销 | 单次 `Route()` 调用的耗时 | P99 < 5 ms（不含 embedding 计算） |

评测输出一张质量-成本散点图，每个基线和每个 `Objective` 预设各一个点，本算法的目标是在同等质量下成本更低，或在同等成本下质量更高。

### 7.4 评测流程

1. 加载公开数据集，按模型 ID 对齐到本仓库的 `Model` 结构。
2. 用数据集的 70% 训练预测器（阶段二、三），30% 测试。
3. 对每个 `Objective` 预设跑一遍 `Route()`，记录每个请求的选择和得分。
4. 查表得到被选模型在该请求上的实际得分，汇总 7.3 节的指标。
5. 输出对比表和 Pareto 图。

评测脚本放在 `eval/` 目录，用 Go 写，运行 `go run ./eval/cmd/eval`。数据集是 RouterBench 0-shot 的 36,497 条样本 × 11 个模型，转换为 `eval/data/routerbench_0shot.json`（5 MB，已入库）；转换脚本 `eval/data/convert.py` 可复现。训练集和测试集按样本 ID 哈希 70/30 划分，能力表只从训练集统计。

### 7.5 评测结果（2026-12-30）

测试集 10,816 条样本。成本单位为美元/请求。

| 策略 | 准确率 | 平均成本 | 相对最强单模型成本 |
| --- | ---: | ---: | ---: |
| Oracle（每题选最便宜的正确模型） | **0.7703** | 0.000144 | 4.5% |
| 最强单模型（gpt-4-1106-preview） | 0.6420 | 0.003233 | 100.0% |
| 静态质量表基线 | 0.6403 | 0.002630 | 81.3% |
| siftline `quality` / static | 0.6403 | 0.002608 | **80.7%** |
| siftline `quality` / elo | 0.6403 | 0.002608 | **80.7%** |
| siftline `speed` / static | 0.5667 | 0.000359 | 11.1% |
| siftline `balanced` / static | 0.5435 | 0.000196 | **6.1%** |
| siftline `balanced` / elo | 0.5435 | 0.000196 | **6.1%** |
| siftline `cost` / static | 0.2181 | 0.000044 | 1.4% |
| siftline `cost` / elo | 0.2181 | 0.000044 | 1.4% |
| 最便宜单模型（mistral-7b-chat） | 0.2175 | 0.000045 | 1.4% |

读数：

- `quality` 与最强单模型准确率持平，成本降到 81%，并在两个维度上都略优于静态表基线。
- `balanced` 用 6% 的成本拿到最强单模型 85% 的准确率。
- Oracle 是天花板：如果预测器能准确判断每道题哪个模型能答对，可以用 4.5% 的成本超过 GPT-4。`balanced` 与 Oracle 之间的差距就是 Elo 和双塔预测器要争取的空间。
- Elo 预测器在这组评测里和静态表**完全一致**。RouterBench 的转换数据只有任务名，没有题目 embedding，同一任务内所有历史胜负的权重相同，请求相关 rating 等于全局 rating，Elo 按设计退化为锚点（即静态表）。这说明退回逻辑正确，但不说明 Elo 没有价值：它的收益来自请求级的相似度，需要带 embedding 的数据才能体现。
- `cost` 退化为全选最便宜模型。在这个价格相差 60 倍、准确率相差 3 倍的池子里，0.20 的质量权重无法抵消成本差距。这个预设适用于便宜模型确实够用的场景，不适用于 RouterBench 这种难度跨度大的评测。
- 评测中没有运行时数据，延迟和负载因子自动退出，得分只由质量和成本决定。`speed` 预设的 0.55 延迟权重被重新分配给质量和成本，行为介于 `balanced` 和 `quality` 之间。

这次评测带来的设计变更：成本归一化从线性比值 `(min/cost)` 改为 `(min/cost)^0.5`。线性比值在 60 倍价差下把所有非最便宜模型压到 0.02 以下，`balanced` 准确率只有 0.5323；加指数后升到 0.5435，成本同时下降。

## 8. 仓库结构

```
siftline/
├── go.mod                   # 零第三方依赖
├── LICENSE                  # Apache-2.0
├── README.md                # 导读与快速上手；细节以本文档为准
├── doc.go                   # 包级说明
├── router.go                # Router 接口、Request、Model、Decision、Trace、各接口类型
├── route.go                 # New()、Option、Route() 主流程 L1 → L2 → L3、评分编排
├── constraint.go            # 内置硬约束（modality、context、tools、privacy、availability）
├── score.go                 # A(m)、G(m)、排序
├── normalize.go             # 4.3 节的归一化函数与权重预设
├── predictor.go             # StaticPredictor（5.1 节）
├── elo.go                   # Battle、BattlesFromRecords、EloPredictor（5.2 节）
├── calibrate.go             # Calibration、FitCalibration（5.4 节，尚未接入 Router）
├── memory.go                # MemoryRecorder、Record、RecordWith、MemorySessionStore、StaticRuntime、RuneTokenEstimator
├── *_test.go                # 单元测试，与被测文件同包
├── eval/
│   ├── dataset.go           # RouterBench 转换数据的加载与 train/test 划分
│   ├── baseline.go          # Strategy 接口、Evaluate、最强/最便宜单模型、静态表、Oracle
│   ├── siftline_strategy.go # 把 Router 适配为 Strategy；BattlesFromDataset、NewEloStrategy
│   ├── report.go            # Markdown 对比表与选择分布表
│   ├── eval_test.go
│   ├── cmd/eval/main.go     # go run ./eval/cmd/eval，7.4 节的评测入口
│   └── data/
│       ├── convert.py       # 从 RouterBench pkl 生成下面的 JSON
│       └── routerbench_0shot.json   # 已入库的评测数据（5 MB）；pkl 不入库
└── examples/
    └── gateway/main.go      # 在 OpenAI 兼容网关中接入的最小示例
```

尚未创建、路线图中提到的目录：`training/`（Python 训练脚本，13.2 节双塔预测器的前置）、`postgres/`（持久化 `Recorder`，13.1 节第 3 项）。

依赖：只使用标准库。embedding 计算通过 `Embedder` 接口由调用方注入，仓库本身不绑定任何 embedding 服务。`Embedder`、`TokenEstimator`、`SessionStore` 等接口定义见 2.1 节。

### 8.1 版本与兼容性

- 模块路径 `github.com/<org>/siftline`，Go 版本跟随最近两个正式发布版。
- v1 之前 API 可能变动，每次变动在 CHANGELOG 中记录迁移方式。
- `Decision`、`Candidate`、`FactorScores`、`FactorValue`、`Trace`、`ConstraintResult` 是下游最常解析的结构，字段只增不改不删；新增字段必须有零值语义。
- `Config` 不直接暴露给下游构造，统一通过 `Option` 函数设置，新增配置项不破坏已有调用。
- `ErrNoCandidate` 是唯一会向调用方返回的库内错误，用 `errors.Is` 判断。其他错误包裹后返回。
- 评分公式的任何改动都算主版本变更，因为会改变同一输入下的选模结果。

## 9. 实施顺序

| 步骤 | 内容 | 状态 | 验收 |
| --- | --- | --- | --- |
| 1 | 接口定义、`Config`、`Option`、内置约束 | ✅ | 单元测试覆盖每条约束的通过和不通过 |
| 2 | 归一化函数和评分公式 | ✅ | 单元测试覆盖 4.5 节的示例，结果一致 |
| 3 | 静态能力表预测器 | ✅ | RouterBench 评测已接入，结果见 7.5 |
| 4 | 相似度加权 Elo 预测器 | ✅ 代码完成；收益待验证 | 无 embedding 时与静态表逐样本一致（有测试）；有 embedding 时的收益在 13.1 节第 2 项验证 |
| 5 | 校准层 | 部分完成 | `Calibration` 和 `FitCalibration` 已实现；接入 `Router` 是 13.1 节第 1 项 |
| 6 | 持久化 `Recorder` | 未开始 | 真实部署的 (请求, 决策, 结果) 能落库，是预测器训练数据的来源；见 13.1 节第 3 项 |
| 7 | 隐私分级约束和出口网络状态 | ✅ | `PrivacyLevel ≥ 1` 时只返回域内模型；`NetworkDegraded` 时公有云模型延迟分下降 |
| 8 | README、示例、评测报告 | 部分完成 | README 含评测结果表；Pareto 图待补 |
| 9 | 双塔预测器和训练脚本 | 未开始，有前置条件 | 前置条件是步骤 6 提供带 embedding 的真实数据；在 RouterBench 上无法验证（见 14 章决策 3） |

步骤 1、2、3、4、7 已完成，5、8 部分完成。当前优先级由 13.1 节决定。

## 10. 风险与未决问题

| 问题 | 影响 | 处理 |
| --- | --- | --- |
| 公开数据集不含域内模型 | 域内模型的质量预测缺少训练数据 | 自采数据，先覆盖 3 类任务 |
| 质量预测器换模型池后失效 | 新模型没有 Elo 分或 embedding | 新模型走阶段一的静态表，积累数据后再切换 |
| 权重预设缺少依据 | 4.4 节的数值是经验值 | 用 7.4 节的评测调整，发布前给出每个预设的 Pareto 点 |
| 延迟归一化的 `k` 值 | 影响慢模型的惩罚力度 | 在评测中对 k ∈ {1, 2, 3} 做敏感性分析 |
| LLM-as-judge 的评分偏差 | 自采数据的质量分不可靠 | 用多个 judge 取中位数，抽样人工核对 |

## 11. 参考资料

- RouteLLM: Learning to Route LLMs with Preference Data. <https://arxiv.org/abs/2406.18665>
- Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing. <https://arxiv.org/abs/2404.14618>
- RouterDC: Query-Based Router by Dual Contrastive Learning. <https://arxiv.org/abs/2409.19886>
- EmbedLLM: Learning Compact Representations of Large Language Models. <https://arxiv.org/abs/2410.02223>
- A Unified Approach to Routing and Cascading for LLMs. <https://arxiv.org/abs/2410.10347>
- RouterBench: A Benchmark for Multi-LLM Routing System. <https://arxiv.org/abs/2403.12031>
- Learning to Route LLMs from Bandit Feedback (BaRP). <https://arxiv.org/abs/2510.07429>
- vLLM semantic-router `multi_factor` selector. <https://github.com/vllm-project/semantic-router/blob/main/src/semantic-router/pkg/selection/multi_factor.go>
- ulab-uiuc/LLMRouter. <https://github.com/ulab-uiuc/LLMRouter>
- 项目内调研笔记：`_knowledge_base/research-云端智能路由算法-20261210.md`、`docs/端云协同与模型路由调研.md`

## 12. 因子设计说明

### 12.1 工业方案列出的信号与本仓库的因子

OpenRouter Auto Router 和 vLLM semantic-router 的公开材料中出现的路由信号有十几个：任务类型、难度、视觉、代码、推理收益、输入价格、输出价格、缓存折扣、TTFT、TPOT、P95 延迟、负载、KV 压力、队列长度、可用性、缓存命中、上下文连续性等。这些是原始信号，不是相互独立的维度。按信息来源归类后只有 5 类，本仓库每类对应一个因子或一条约束：

| 类别 | 包含的原始信号 | 本仓库的处理 |
| --- | --- | --- |
| 能力匹配 | 任务类型、难度、视觉、代码、推理收益、基准分 | 合并为质量预测 `q̂` 一个因子，由预测器内部使用这些信号 |
| 成本 | 输入价格、输出价格、缓存折扣 | 合并为成本因子，缓存折扣 v0.1 不计入 |
| 延迟 | TTFT、TPOT、端到端 P95 | 合并为一个延迟因子，v0.1 取端到端 P95；TTFT 和 TPOT 的区分见 12.4 |
| 容量 | 负载、KV 压力、队列长度、可用性、headroom | 负载进入负载因子，可用性进入 L1 硬约束；KV 压力、队列长度、headroom 与并发数高度共线，由并发数代表，v0.1 不单独采集 |
| 会话 | 缓存命中、上下文连续性、任务是否切换 | 合并为会话亲和因子，缓存命中率 v0.1 只记录不评分，任务切换时取消亲和惩罚 |

vLLM `multi_factor` 也是这样处理的：它的配置里有 `KVPressure`、`Headroom`、`Queue`、`CacheAffinity` 四个权重字段，但代码在构造时把这四个权重置零，只有质量、延迟、成本、负载四个参与打分。

### 12.2 为什么不把每个信号都作为独立因子

- **共线性**。KV 压力、队列长度、并发数高度相关，同时进入加性公式会让“忙”这件事被重复计算，权重失去意义。
- **误差叠加**。难度、推理收益这类信号本身需要一个小模型预测，它们的误差会叠加到主公式里。放进 `q̂` 预测器内部，至少可以让预测器的训练目标统一吸收这部分误差。
- **调参不可控**。4 个权重可以在 Pareto 曲线上调出来，十几个权重的组合空间无法靠人工调优。
- **可解释性**。用户问“为什么选了模型 B”，回答“质量 0.32 + 成本 0.08 + 延迟 0.13 + 负载 0.05”很清楚，十几项相加没人看得懂。

### 12.3 什么时候应该增加因子

一个信号满足以下任一条件时，值得提升为独立因子：

1. **不能被现有因子表达**。例如以后支持多区域部署，“区域亲和”是独立于质量和成本的维度。
2. **数据源和刷新机制不同**。价格表按月更新，负载按秒采样，两者的采集方式和失效节奏不同，所以必须分开。
3. **业务需要单独控制**。如果产品要求可以单独关闭缓存亲和性，它必须是独立因子。

每增加一个因子都要回答两个问题：它与现有因子的相关系数是多少？加入后 Pareto 曲线有没有变好？两个答案都不理想时不要加。

### 12.4 刻意没有作为独立因子的信号

| 信号 | 处理方式 | 原因 |
| --- | --- | --- |
| 推理强度 | 通过 `Request.ReasoningEffort` 传入，作为预测器的输入特征 | 它是调用方显式传的参数，不是模型属性，所以不单独设权重 |
| TTFT 与 TPOT 分开 | 合并为一个延迟因子 | 只对流式场景有意义，v0.1 不区分 |
| 缓存命中率 | 记录在 `FactorScores`，不评分 | 与会话亲和高度相关，v0.2 考虑提升为乘性因子 |
| 模型新鲜度、供应商偏好 | 不进入算法 | 是运维策略，放在网关配置 |

### 12.5 演进路径

| 阶段 | 因子数 | 变化 |
| --- | --- | --- |
| 当前 | 4 加性 + 1 乘性 | 质量、成本、延迟、负载 + 会话亲和 |
| 触发后 | 4 加性 + 2 乘性 | 缓存命中率提升为乘性因子。触发条件：12.3 节评估通过，且 `Recorder` 数据显示缓存命中率与 `g_affinity` 的相关系数低于 0.5 |
| 按需 | 按需 | 多区域部署时增加区域亲和乘性因子 |

版本号以 13 章路线图为准，本节只描述因子随触发条件的演进，不绑定版本号。

每次增加因子都按 12.3 节的标准评估，并更新 7.3 节的评测结果。

## 13. 路线图

按依赖关系排列，每一阶段以上一阶段的产出为输入。优先级的依据见 14 章决策记录。

### 13.1 近期：让算法在真实数据上可信（v0.3）

目标：补齐让预测器收益可验证、让真实数据能沉淀的两块基础设施。Elo 预测器在 RouterBench 上与静态表持平（见 7.5 节），原因是数据集没有题目 embedding；在补上带 embedding 的评测之前，不再投入新的预测器算法。

| 序号 | 任务 | 触发条件 | 做法 | 验收标准 | 接口变化 |
| --- | --- | --- | --- | --- | --- |
| 1 | 校准层接入 `Router` | 已满足，`FitCalibration` 已实现 | 新增 `WithCalibration(map[modelID]Calibration)` Option；`quality` 阶段在预测器输出后、评分前对每个候选应用 `Calibration.Apply`；无校准参数的模型原样透传 | 在 `eval` 包导出 `BrierScore`，报告增加校准前后的 Brier 列；RouterBench train split 拟合、test split 评测，校准后的 Brier 低于未校准；预测器错误仍走 `fallback` | 新增一个 `Option`，`Trace.Predictor` 追加校准版本标记 |
| 2 | 带 embedding 的 RouterBench 评测 | 已满足，pkl 含 `prompt` 字段 | 用一次 embedding 模型为 36,497 条题目生成向量，存为 `routerbench_0shot_emb.json`（不入库，提供下载脚本）；`NewEloStrategy` 配置 `Embedder` 从文件读取向量 | `elo` 与 `static` 在同一张表上有可解释的差异；若 `balanced` 准确率提升 ≥ 2 个百分点则继续投资预测器，否则记录到 14 章并换方向 | 无 |
| 3 | 持久化 `Recorder` | 已满足 | 新增 `postgres` 子包实现 `Recorder`，表结构对应 `Record`；`Request` 字段按 `PrivacyLevel` 决定是否落库；提供 `LoadRecords` 供 `BattlesFromRecords` 使用 | 单元测试覆盖写入、读取和隐私过滤；不引入 ORM，用 `database/sql` | 新增子包，核心包不变 |
| 4 | Pareto 曲线图 | 已满足 | 把 7.5 节的表画成准确率-成本散点图，放进 README | 图中每个策略一个点，Oracle 和最强单模型作为参考线 | 无 |

四项互不依赖，但 2 的结论决定是否继续做 13.2 节的预测器，所以 2 应尽早做。

### 13.2 中期：让预测器随数据成长（v0.4）

目标：缩小 `balanced` 与 Oracle 之间的差距。当前差距 22.7 个百分点，全部来自质量预测的精度。进入本阶段的前置条件：13.1 节第 2 项证明请求级相似度确实能提升预测，或第 3 项的持久化 Recorder 已积累上千条真实记录。

| 任务 | 触发条件 | 做法 | 接口变化 |
| --- | --- | --- | --- |
| 双塔预测器 | 有上千条带 embedding 的记录 | Python 训练脚本导出 JSON 权重，Go 侧推理，见 5.3 节 | 新增 `DualTowerPredictor`，实现 `QualityPredictor` |
| 预测器集成 | 两个以上预测器可用 | 按各自在验证集上的准确率加权 | 新增 `EnsemblePredictor`，实现 `QualityPredictor` |
| 三个预测器在同一数据上对比 | 三个预测器都有实现 | 同一张表加行，数据必须是带 embedding 的 | 无 |

三个预测器共用 `QualityPredictor` 接口，外层评分公式不变。用户换预测器只改一个 Option。

### 13.3 远期：按需扩展（v0.5+）

三个方向互不依赖，哪个需求先来先做哪个。

| 方向 | 触发条件 | 做法 | 对核心公式的影响 |
| --- | --- | --- | --- |
| 因子插件化 | 用户要加“区域亲和”、“缓存命中率”等新维度 | 四个硬编码因子改为 `Factor` 接口，`score.go` 变成因子容器 | 无，新因子注册即生效 |
| 级联策略 | 用户要“先试小模型，不行再升级” | 另起 `cascade` 包，Siftline 作为排序器，验证器判断是否升级 | 无，Siftline 只负责排序 |
| 权重自适应 | 用户要根据反馈自动调权重 | 用 `Recorder` 数据驱动 bandit 策略，定期更新 `Weights` | 无，权重本来就是输入 |

设计原则：Siftline 只回答“给定请求和候选集，哪个更好”，其他职责（是否上云、是否级联、是否验证）由独立的算法承担，通过接口组合。

## 14. 决策记录

记录改变方向或确定优先级的判断。只追加，不删除；被推翻的决策保留并标注"已被决策 N 推翻"。

### 决策 1（2026-12-29）：成本归一化使用带指数的比值

- **背景**：RouterBench 上模型价格相差 60 倍，线性比值 `(min/cost)` 把所有非最便宜模型的成本分压到 0.02 以下。
- **决定**：改为 `(min/cost)^α`，α 默认 0.5。
- **结果**：`balanced` 准确率 0.5323 → 0.5435，成本同时下降。
- **状态**：有效。

### 决策 2（2026-12-30）：Elo 预测器以能力表为锚，不再单独输出 σ(R)

- **背景**：Bradley-Terry 的 rating 是相对量，只有差值有意义。最初按设计文档写成 `σ(R/400)`，在 10:0 的胜负下两个模型的 quality 只差 0.003，评分公式无法区分。
- **决定**：`q̂ = Anchor[m][task] + Gain · (R_local − R_global)`，Anchor 与能力表同构，缺口回退顺序与 `StaticPredictor` 一致。
- **理由**：保证无 embedding 时 Elo 逐样本等于静态表，不会比阶段一差；有 embedding 时按 rating 偏移修正。
- **状态**：有效。

### 决策 3（2026-12-30）：在补上带 embedding 的评测之前，暂停投入新的预测器算法

- **背景**：Elo 在 RouterBench 上与静态表完全一致（0.6403 / 0.5435），原因是数据集没有题目 embedding，同一任务内所有历史胜负权重相同。双塔预测器依赖同样的输入，在这个数据上也会持平。
- **决定**：先做 13.1 节的四项基础设施，其中第 2 项（带 embedding 的评测）的结果决定是否进入 13.2 节。
- **判断标准**：带 embedding 后 `balanced` 准确率提升 ≥ 2 个百分点，继续做预测器；否则记录到本章，转向其他方向（例如按题目难度而非相似度路由）。
- **状态**：有效。

### 决策 4（2026-12-30）：`Decision` 不携带原始请求

- **背景**：`BattlesFromRecords` 需要请求的文本和任务类型。最初把 `*Request` 挂在 `Trace` 上，评审指出这会让请求全文随 `Decision` 进入 `Recorder`，绕过 `PrivacyLevel` 的保护。
- **决定**：`Trace` 不持有请求；`MemoryRecorder.RecordWith` 由调用方显式传入请求并深拷贝保存，`Record` 不保留请求。
- **理由**：隐私保护必须是默认行为，记录请求需要显式选择。
- **状态**：有效。
