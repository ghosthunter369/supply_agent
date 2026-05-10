package graph

import (
	"context"
	"fmt"
	"math/rand"
	"sort"
	"strings"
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
}

// ThoughtNode represents one node in the reasoning tree.
type ThoughtNode struct {
	ID       string
	Thought  string
	Score    float64
	Depth    int
	Children []*ThoughtNode
}

// ReasonStep is a linearized step in the best path.
type ReasonStep struct {
	Thought      string
	RequiresTool bool
	ToolName     string
	ToolInput    map[string]string
}

// ReasonPath is the best linearized reasoning path.
type ReasonPath struct {
	Steps      []ReasonStep
	TotalScore float64
}

// ReasoningGraph implements a beam-search Tree-of-Thought expander.
type ReasoningGraph struct {
	cfg Config
}

// NewReasoningGraph creates a reasoning graph with the given config.
func NewReasoningGraph(cfg Config) *ReasoningGraph {
	return &ReasoningGraph{cfg: cfg}
}

// Expand generates a tree of reasoning thoughts for the given query.
// In a full implementation this would call the LLM iteratively;
// here it uses a structured heuristic to model the flow.
func (g *ReasoningGraph) Expand(ctx context.Context, query string, _ interface{}) ([]*ThoughtNode, error) {
	root := &ThoughtNode{
		ID:      "root",
		Thought: fmt.Sprintf("Analyzing query: %q", query),
		Score:   1.0,
		Depth:   0,
	}

	// Simulate 3-level beam expansion
	candidates := []*ThoughtNode{root}
	for depth := 1; depth <= g.cfg.MaxDepth && depth <= 3; depth++ {
		var nextLevel []*ThoughtNode
		for _, parent := range candidates {
			children := g.generateChildren(parent, query, depth)
			parent.Children = children
			nextLevel = append(nextLevel, children...)
		}
		// Beam prune
		sort.Slice(nextLevel, func(i, j int) bool {
			return nextLevel[i].Score > nextLevel[j].Score
		})
		if len(nextLevel) > g.cfg.BeamWidth {
			nextLevel = nextLevel[:g.cfg.BeamWidth]
		}
		candidates = nextLevel
	}

	return []*ThoughtNode{root}, nil
}

func (g *ReasoningGraph) generateChildren(parent *ThoughtNode, query string, depth int) []*ThoughtNode {
	templates := []struct {
		thought string
		score   float64
	}{
		{"Identify key risk dimensions: supplier concentration, geopolitical exposure, logistics dependencies", 0.90},
		{"Cross-reference historical disruption patterns from memory context", 0.85},
		{"Call SupplierRiskScorer to quantify Tier-1 and Tier-2 supplier vulnerability", 0.88},
		{"Fetch real-time news signals for relevant regions and industries", 0.82},
		{"Run geopolitical risk mapping for affected trade corridors", 0.80},
		{"Project inventory shortfall scenarios under P50/P90/P99 disruption assumptions", 0.78},
		{"Analyze financial health of top-5 alternative suppliers", 0.75},
		{"Synthesize mitigation recommendations with cost-benefit weighting", 0.92},
	}

	// Select beam-width children pseudo-randomly but deterministically
	var children []*ThoughtNode
	for i := 0; i < g.cfg.BeamWidth && i < len(templates); i++ {
		t := templates[(depth*g.cfg.BeamWidth+i)%len(templates)]
		children = append(children, &ThoughtNode{
			ID:      fmt.Sprintf("node-%d-%d-%d", depth, i, rand.Intn(1000)),
			Thought: t.thought,
			Score:   t.score * parent.Score,
			Depth:   depth,
		})
	}
	return children
}

// SelectBestPath performs greedy best-first traversal of the thought tree.
func (g *ReasoningGraph) SelectBestPath(roots []*ThoughtNode) ReasonPath {
	var steps []ReasonStep
	var totalScore float64

	var traverse func(node *ThoughtNode)
	traverse = func(node *ThoughtNode) {
		step := ReasonStep{Thought: node.Thought}
		totalScore += node.Score

		// Heuristic: nodes mentioning a scorer/fetcher need tool calls
		lower := strings.ToLower(node.Thought)
		switch {
		case strings.Contains(lower, "supplierriskscore"):
			step.RequiresTool = true
			step.ToolName = "SupplierRiskScorer"
			step.ToolInput = map[string]string{"mode": "full_scan"}
		case strings.Contains(lower, "news"):
			step.RequiresTool = true
			step.ToolName = "NewsIntelligenceFetcher"
			step.ToolInput = map[string]string{"lookback_days": "7"}
		case strings.Contains(lower, "geopolit"):
			step.RequiresTool = true
			step.ToolName = "GeopoliticalRiskMapper"
			step.ToolInput = map[string]string{"regions": "all"}
		case strings.Contains(lower, "inventory"):
			step.RequiresTool = true
			step.ToolName = "InventoryProjector"
			step.ToolInput = map[string]string{"scenarios": "P50,P90,P99"}
		case strings.Contains(lower, "financial"):
			step.RequiresTool = true
			step.ToolName = "FinancialHealthAnalyzer"
			step.ToolInput = map[string]string{"top_n": "5"}
		}

		steps = append(steps, step)

		// Follow highest-scoring child
		if len(node.Children) > 0 {
			best := node.Children[0]
			for _, c := range node.Children[1:] {
				if c.Score > best.Score {
					best = c
				}
			}
			if best.Score >= g.cfg.PruneThreshold {
				traverse(best)
			}
		}
	}

	for _, root := range roots {
		traverse(root)
	}

	return ReasonPath{Steps: steps, TotalScore: totalScore}
}
