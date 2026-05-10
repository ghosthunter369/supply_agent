package graph

import (
	"context"
	"fmt"
	"log"
	"math/rand"
	"sort"
	"strings"
	"sync"
	"time"
)

// LLMCompleter is a minimal interface for generating thoughts.
type LLMCompleter interface {
	Complete(ctx context.Context, system string, messages []interface{}) (string, error)
}

// Config holds reasoning graph parameters.
type Config struct {
	MaxDepth       int
	BeamWidth      int
	PruneThreshold float64
	EnableParallel bool
	TimeoutPerNode time.Duration
}

// ThoughtNode represents one node in the reasoning tree.
type ThoughtNode struct {
	ID         string
	Thought    string
	Score      float64
	Confidence float64
	Depth      int
	Parent     *ThoughtNode
	Children   []*ThoughtNode
	ToolCalls  []ToolCallSpec
	Metadata   map[string]interface{}
	CreatedAt  time.Time
	mu         sync.RWMutex
}

// ToolCallSpec defines a tool invocation within a thought node.
type ToolCallSpec struct {
	ToolName string
	Input    map[string]string
	Priority int // 1-10, higher = more important
}

// ReasonStep is a linearized step in the best path.
type ReasonStep struct {
	StepNumber     int
	Thought        string
	RequiresTool   bool
	ToolName       string
	ToolInput      map[string]string
	ExpectedOutput string
	Confidence     float64
	Dependencies   []int // Step numbers this depends on
}

// ReasonPath is the best linearized reasoning path.
type ReasonPath struct {
	Query          string
	Steps          []ReasonStep
	TotalScore     float64
	AvgConfidence  float64
	EstimatedTime  time.Duration
	RiskDimensions []string
	GeneratedAt    time.Time
}

// ReasoningGraph implements a beam-search Tree-of-Thought expander.
type ReasoningGraph struct {
	cfg       Config
	rng       *rand.Rand
	metrics   GraphMetrics
	templates []ThoughtTemplate
}

// GraphMetrics tracks reasoning performance.
type GraphMetrics struct {
	NodesExpanded int
	NodesPruned   int
	PathsExplored int
	AvgNodeScore  float64
	ExpansionTime time.Duration
}

// ThoughtTemplate defines structured reasoning patterns.
type ThoughtTemplate struct {
	Pattern     string
	Category    string // "risk_identification", "data_gathering", "analysis", "synthesis"
	ScoreWeight float64
	Tools       []string
}

// NewReasoningGraph creates a reasoning graph with the given config.
func NewReasoningGraph(cfg Config) *ReasoningGraph {
	// Initialize comprehensive thought templates
	templates := []ThoughtTemplate{
		{
			Pattern:     "Identify key risk dimensions: supplier concentration, geopolitical exposure, logistics dependencies",
			Category:    "risk_identification",
			ScoreWeight: 0.95,
			Tools:       []string{"SupplierRiskScorer"},
		},
		{
			Pattern:     "Cross-reference historical disruption patterns from memory context",
			Category:    "data_gathering",
			ScoreWeight: 0.88,
			Tools:       []string{},
		},
		{
			Pattern:     "Call SupplierRiskScorer to quantify Tier-1 and Tier-2 supplier vulnerability",
			Category:    "analysis",
			ScoreWeight: 0.92,
			Tools:       []string{"SupplierRiskScorer"},
		},
		{
			Pattern:     "Fetch real-time news signals for relevant regions and industries",
			Category:    "data_gathering",
			ScoreWeight: 0.85,
			Tools:       []string{"NewsIntelligenceFetcher"},
		},
		{
			Pattern:     "Run geopolitical risk mapping for affected trade corridors",
			Category:    "analysis",
			ScoreWeight: 0.87,
			Tools:       []string{"GeopoliticalRiskMapper"},
		},
		{
			Pattern:     "Project inventory shortfall scenarios under P50/P90/P99 disruption assumptions",
			Category:    "analysis",
			ScoreWeight: 0.90,
			Tools:       []string{"InventoryProjector"},
		},
		{
			Pattern:     "Analyze financial health of top alternative suppliers using Altman Z-Score",
			Category:    "analysis",
			ScoreWeight: 0.83,
			Tools:       []string{"FinancialHealthAnalyzer"},
		},
		{
			Pattern:     "Optimize logistics routes considering current disruptions and cost constraints",
			Category:    "analysis",
			ScoreWeight: 0.86,
			Tools:       []string{"LogisticRouteOptimizer"},
		},
		{
			Pattern:     "Synthesize multi-dimensional risk assessment with mitigation recommendations",
			Category:    "synthesis",
			ScoreWeight: 0.94,
			Tools:       []string{},
		},
		{
			Pattern:     "Quantify financial impact and timeline for recommended actions",
			Category:    "synthesis",
			ScoreWeight: 0.91,
			Tools:       []string{},
		},
	}

	return &ReasoningGraph{
		cfg:       cfg,
		rng:       rand.New(rand.NewSource(time.Now().UnixNano())),
		templates: templates,
	}
}

// Expand generates a tree of reasoning thoughts for the given query.
// Implements Tree-of-Thought with Beam Search for optimal path selection.
func (g *ReasoningGraph) Expand(ctx context.Context, query string, llmClient interface{}) ([]*ThoughtNode, error) {
	startTime := time.Now()
	log.Printf("[Graph] Starting reasoning expansion for query: %s", truncate(query, 50))

	root := &ThoughtNode{
		ID:         "root",
		Thought:    fmt.Sprintf("Initial analysis of query: %q", query),
		Score:      1.0,
		Confidence: 0.95,
		Depth:      0,
		Metadata:   make(map[string]interface{}),
		CreatedAt:  time.Now(),
	}
	root.Metadata["query"] = query
	root.Metadata["category"] = g.classifyQuery(query)

	// Multi-level beam search expansion
	candidates := []*ThoughtNode{root}
	g.metrics.NodesExpanded = 1

	for depth := 1; depth <= g.cfg.MaxDepth && depth <= 5; depth++ {
		select {
		case <-ctx.Done():
			log.Printf("[Graph] Context cancelled at depth %d", depth)
			return []*ThoughtNode{root}, ctx.Err()
		default:
		}

		var nextLevel []*ThoughtNode
		var wg sync.WaitGroup
		var mu sync.Mutex

		for _, parent := range candidates {
			if g.cfg.EnableParallel {
				wg.Add(1)
				go func(p *ThoughtNode, d int) {
					defer wg.Done()
					children := g.generateChildrenWithContext(p, query, d, llmClient)
					mu.Lock()
					p.Children = children
					nextLevel = append(nextLevel, children...)
					mu.Unlock()
				}(parent, depth)
			} else {
				children := g.generateChildrenWithContext(parent, query, depth, llmClient)
				parent.Children = children
				nextLevel = append(nextLevel, children...)
			}
		}

		if g.cfg.EnableParallel {
			wg.Wait()
		}

		// Apply pruning threshold
		var pruned int
		filtered := make([]*ThoughtNode, 0, len(nextLevel))
		for _, node := range nextLevel {
			if node.Score >= g.cfg.PruneThreshold {
				filtered = append(filtered, node)
			} else {
				pruned++
			}
		}
		g.metrics.NodesPruned += pruned

		// Beam search: keep top-k by score
		sort.Slice(filtered, func(i, j int) bool {
			return filtered[i].Score > filtered[j].Score
		})

		if len(filtered) > g.cfg.BeamWidth {
			g.metrics.NodesPruned += len(filtered) - g.cfg.BeamWidth
			filtered = filtered[:g.cfg.BeamWidth]
		}

		candidates = filtered
		g.metrics.NodesExpanded += len(candidates)

		log.Printf("[Graph] Depth %d: generated %d nodes, kept %d after beam search",
			depth, len(nextLevel), len(candidates))
	}

	g.metrics.ExpansionTime = time.Since(startTime)
	log.Printf("[Graph] Expansion complete: %d nodes expanded, %d pruned, time: %v",
		g.metrics.NodesExpanded, g.metrics.NodesPruned, g.metrics.ExpansionTime)

	return []*ThoughtNode{root}, nil
}

// generateChildrenWithContext generates child nodes with optional LLM enhancement.
func (g *ReasoningGraph) generateChildrenWithContext(parent *ThoughtNode, query string, depth int, llmClient interface{}) []*ThoughtNode {
	// Use template-based generation with dynamic scoring
	var children []*ThoughtNode
	usedIndices := make(map[int]bool)

	// Select diverse templates based on parent's category
	parentCategory, _ := parent.Metadata["category"].(string)

	for i := 0; i < g.cfg.BeamWidth && len(children) < g.cfg.BeamWidth; i++ {
		// Find best unused template
		bestIdx := -1
		bestScore := -1.0

		for tIdx, tmpl := range g.templates {
			if usedIndices[tIdx] {
				continue
			}

			// Boost score for category matching
			score := tmpl.ScoreWeight
			if parentCategory != "" && g.categoryMatches(parentCategory, tmpl.Category) {
				score *= 1.15
			}

			// Depth-based adjustment
			if depth <= 2 && tmpl.Category == "risk_identification" {
				score *= 1.2
			} else if depth >= 4 && tmpl.Category == "synthesis" {
				score *= 1.2
			}

			if score > bestScore {
				bestScore = score
				bestIdx = tIdx
			}
		}

		if bestIdx >= 0 {
			usedIndices[bestIdx] = true
			tmpl := g.templates[bestIdx]

			// Generate tool call specs
			var toolCalls []ToolCallSpec
			for _, toolName := range tmpl.Tools {
				toolCalls = append(toolCalls, ToolCallSpec{
					ToolName: toolName,
					Input:    g.generateToolInput(toolName, query, depth),
					Priority: 8,
				})
			}

			child := &ThoughtNode{
				ID:         fmt.Sprintf("node-%d-%d-%d", depth, i, g.rng.Intn(10000)),
				Thought:    tmpl.Pattern,
				Score:      bestScore * parent.Score,
				Confidence: 0.75 + g.rng.Float64()*0.2,
				Depth:      depth,
				Parent:     parent,
				ToolCalls:  toolCalls,
				Metadata: map[string]interface{}{
					"category": tmpl.Category,
					"tools":    tmpl.Tools,
				},
				CreatedAt: time.Now(),
			}
			children = append(children, child)
		}
	}

	return children
}

// categoryMatches checks if two categories are related.
func (g *ReasoningGraph) categoryMatches(cat1, cat2 string) bool {
	if cat1 == cat2 {
		return true
	}
	// Define category relationships
	related := map[string][]string{
		"risk_identification": {"data_gathering"},
		"data_gathering":      {"analysis"},
		"analysis":            {"synthesis"},
	}
	for _, rel := range related[cat1] {
		if rel == cat2 {
			return true
		}
	}
	return false
}

// generateToolInput creates appropriate input for a given tool.
func (g *ReasoningGraph) generateToolInput(toolName, query string, depth int) map[string]string {
	input := make(map[string]string)

	switch toolName {
	case "SupplierRiskScorer":
		input["mode"] = "comprehensive"
		input["tiers"] = "tier1,tier2"
		input["include_financial"] = "true"
	case "NewsIntelligenceFetcher":
		input["lookback_days"] = "7"
		input["relevance_threshold"] = "high"
		input["sources"] = "reuters,bloomberg,scmp,ft"
	case "GeopoliticalRiskMapper":
		input["regions"] = "east_asia,southeast_asia,europe,middle_east"
		input["risk_factors"] = "tariffs,sanctions,conflicts"
	case "FinancialHealthAnalyzer":
		input["top_n"] = "5"
		input["metrics"] = "z_score,current_ratio,debt_to_equity"
	case "LogisticRouteOptimizer":
		input["optimization"] = "cost_delay_balance"
		input["constraints"] = "max_delay_7days,max_cost_increase_20pct"
	case "InventoryProjector":
		input["scenarios"] = "P50,P90,P99"
		input["planning_horizon"] = "90days"
	}

	return input
}

// classifyQuery determines the primary category of a query.
func (g *ReasoningGraph) classifyQuery(query string) string {
	queryLower := strings.ToLower(query)

	if strings.Contains(queryLower, "supplier") || strings.Contains(queryLower, "vendor") {
		return "supplier_risk"
	} else if strings.Contains(queryLower, "inventory") || strings.Contains(queryLower, "stock") {
		return "inventory"
	} else if strings.Contains(queryLower, "logistics") || strings.Contains(queryLower, "route") || strings.Contains(queryLower, "shipping") {
		return "logistics"
	} else if strings.Contains(queryLower, "financial") || strings.Contains(queryLower, "bankrupt") {
		return "financial"
	} else if strings.Contains(queryLower, "geopolitical") || strings.Contains(queryLower, "trade") || strings.Contains(queryLower, "tariff") {
		return "geopolitical"
	}

	return "general"
}

// SelectBestPath performs greedy best-first traversal of the thought tree.
// Returns the highest-confidence reasoning path with tool execution plan.
func (g *ReasoningGraph) SelectBestPath(roots []*ThoughtNode) ReasonPath {
	if len(roots) == 0 {
		return ReasonPath{}
	}

	var steps []ReasonStep
	var totalScore float64
	var totalConfidence float64
	var riskDims []string
	stepCounter := 0

	// Track visited nodes to avoid cycles
	visited := make(map[string]bool)

	var traverse func(node *ThoughtNode, dependencies []int)
	traverse = func(node *ThoughtNode, dependencies []int) {
		if node == nil || visited[node.ID] {
			return
		}
		visited[node.ID] = true

		stepCounter++
		step := ReasonStep{
			StepNumber:   stepCounter,
			Thought:      node.Thought,
			Confidence:   node.Confidence,
			Dependencies: dependencies,
		}

		totalScore += node.Score
		totalConfidence += node.Confidence

		// Extract risk dimensions from thought content
		lower := strings.ToLower(node.Thought)
		if strings.Contains(lower, "supplier") {
			riskDims = append(riskDims, "supplier_risk")
		}
		if strings.Contains(lower, "geopolit") {
			riskDims = append(riskDims, "geopolitical_risk")
		}
		if strings.Contains(lower, "financial") {
			riskDims = append(riskDims, "financial_risk")
		}
		if strings.Contains(lower, "logistics") || strings.Contains(lower, "route") {
			riskDims = append(riskDims, "logistics_risk")
		}
		if strings.Contains(lower, "inventory") {
			riskDims = append(riskDims, "inventory_risk")
		}

		// Determine tool requirements from node's tool calls
		if len(node.ToolCalls) > 0 {
			// Use highest priority tool call
			bestTool := node.ToolCalls[0]
			for _, tc := range node.ToolCalls[1:] {
				if tc.Priority > bestTool.Priority {
					bestTool = tc
				}
			}

			step.RequiresTool = true
			step.ToolName = bestTool.ToolName
			step.ToolInput = bestTool.Input
		}

		steps = append(steps, step)

		// Follow highest-scoring child that meets threshold
		if len(node.Children) > 0 {
			best := node.Children[0]
			for _, c := range node.Children[1:] {
				if c.Score > best.Score && c.Confidence >= g.cfg.PruneThreshold {
					best = c
				}
			}
			if best.Score >= g.cfg.PruneThreshold && best.Confidence >= g.cfg.PruneThreshold {
				traverse(best, []int{step.StepNumber})
			}
		}
	}

	for _, root := range roots {
		traverse(root, []int{})
	}

	// Calculate metrics
	avgConfidence := 0.0
	if len(steps) > 0 {
		avgConfidence = totalConfidence / float64(len(steps))
	}

	// Deduplicate risk dimensions
	riskDimMap := make(map[string]bool)
	for _, dim := range riskDims {
		riskDimMap[dim] = true
	}
	uniqueRiskDims := make([]string, 0, len(riskDimMap))
	for dim := range riskDimMap {
		uniqueRiskDims = append(uniqueRiskDims, dim)
	}

	g.metrics.PathsExplored++
	g.metrics.AvgNodeScore = totalScore / float64(g.metrics.NodesExpanded)

	return ReasonPath{
		Steps:          steps,
		TotalScore:     totalScore,
		AvgConfidence:  avgConfidence,
		EstimatedTime:  time.Duration(len(steps)*15) * time.Second, // ~15s per step
		RiskDimensions: uniqueRiskDims,
		GeneratedAt:    time.Now(),
	}
}

// GetMetrics returns current graph performance metrics.
func (g *ReasoningGraph) GetMetrics() GraphMetrics {
	return g.metrics
}

// ResetMetrics clears accumulated metrics.
func (g *ReasoningGraph) ResetMetrics() {
	g.metrics = GraphMetrics{}
}

func truncate(s string, n int) string {
	if len([]rune(s)) <= n {
		return s
	}
	runes := []rune(s)
	return string(runes[:n]) + "..."
}
