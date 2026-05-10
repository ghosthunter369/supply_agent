package tools

import (
	"context"
	"fmt"
	"math/rand"
	"time"
)

// Tool is the interface every agent tool must implement.
type Tool interface {
	Name() string
	Description() string
	Execute(ctx context.Context, input map[string]string) (string, error)
}

// Registry holds all registered tools.
type Registry struct {
	tools map[string]Tool
}

// NewRegistry returns an empty tool registry.
func NewRegistry() *Registry {
	return &Registry{tools: make(map[string]Tool)}
}

// Register adds a tool to the registry.
func (r *Registry) Register(t Tool) {
	r.tools[t.Name()] = t
}

// Get retrieves a tool by name.
func (r *Registry) Get(name string) (Tool, bool) {
	t, ok := r.tools[name]
	return t, ok
}

// List returns all tool names.
func (r *Registry) List() []string {
	names := make([]string, 0, len(r.tools))
	for n := range r.tools {
		names = append(names, n)
	}
	return names
}

// ---------------------------------------------------------------------------
// SupplierRiskScorer
// ---------------------------------------------------------------------------

type SupplierRiskScorer struct{}

func NewSupplierRiskScorer() *SupplierRiskScorer { return &SupplierRiskScorer{} }
func (t *SupplierRiskScorer) Name() string        { return "SupplierRiskScorer" }
func (t *SupplierRiskScorer) Description() string {
	return "Scores Tier-1 and Tier-2 suppliers across financial, geopolitical, and operational risk axes."
}
func (t *SupplierRiskScorer) Execute(_ context.Context, input map[string]string) (string, error) {
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	suppliers := []string{"AlphaManufacturing", "BetaComponents", "GammaLogistics", "DeltaRaw", "EpsilonParts"}
	result := "Supplier Risk Scores (0-100, higher = riskier):\n"
	for _, s := range suppliers {
		score := 20 + rng.Intn(70)
		tier := "Tier-1"
		if rng.Float32() > 0.6 {
			tier = "Tier-2"
		}
		result += fmt.Sprintf("  [%s] %s: %d/100\n", tier, s, score)
	}
	result += fmt.Sprintf("\nMode: %s | Scanned: %d suppliers", input["mode"], len(suppliers))
	return result, nil
}

// ---------------------------------------------------------------------------
// NewsIntelligenceFetcher
// ---------------------------------------------------------------------------

type NewsIntelligenceFetcher struct{}

func NewNewsIntelligenceFetcher() *NewsIntelligenceFetcher { return &NewsIntelligenceFetcher{} }
func (t *NewsIntelligenceFetcher) Name() string             { return "NewsIntelligenceFetcher" }
func (t *NewsIntelligenceFetcher) Description() string {
	return "Fetches and classifies supply-chain-relevant news signals from global sources."
}
func (t *NewsIntelligenceFetcher) Execute(_ context.Context, input map[string]string) (string, error) {
	headlines := []string{
		"[HIGH] Port of Shanghai congestion up 34% due to typhoon season delays",
		"[MED]  Semiconductor fab in Taiwan reports 7-day maintenance shutdown",
		"[HIGH] US-China tariff escalation targets rare-earth component imports",
		"[LOW]  European rail freight capacity increases by 12% Q3",
		"[MED]  Indonesia palm oil export quota reduced by government decree",
	}
	result := fmt.Sprintf("News Intelligence (last %s days):\n", input["lookback_days"])
	for _, h := range headlines {
		result += "  " + h + "\n"
	}
	return result, nil
}

// ---------------------------------------------------------------------------
// LogisticRouteOptimizer
// ---------------------------------------------------------------------------

type LogisticRouteOptimizer struct{}

func NewLogisticRouteOptimizer() *LogisticRouteOptimizer { return &LogisticRouteOptimizer{} }
func (t *LogisticRouteOptimizer) Name() string            { return "LogisticRouteOptimizer" }
func (t *LogisticRouteOptimizer) Description() string {
	return "Finds optimal alternative routing under current disruption conditions."
}
func (t *LogisticRouteOptimizer) Execute(_ context.Context, input map[string]string) (string, error) {
	return fmt.Sprintf(`Route Optimization Result:
  Primary route (Shenzhen->LA): CONGESTED (delay +11 days)
  Alt route A (Shenzhen->Vancouver->Rail): cost +8%%, delay +3 days [RECOMMENDED]
  Alt route B (Shenzhen->Rotterdam->Air freight): cost +42%%, delay -2 days
  Alt route C (Malaysia->Singapore->Transhipment): cost +15%%, delay +5 days
  Input params: %v`, input), nil
}

// ---------------------------------------------------------------------------
// FinancialHealthAnalyzer
// ---------------------------------------------------------------------------

type FinancialHealthAnalyzer struct{}

func NewFinancialHealthAnalyzer() *FinancialHealthAnalyzer { return &FinancialHealthAnalyzer{} }
func (t *FinancialHealthAnalyzer) Name() string             { return "FinancialHealthAnalyzer" }
func (t *FinancialHealthAnalyzer) Description() string {
	return "Analyzes Altman Z-Score, current ratio, and debt-to-equity for supplier financial stability."
}
func (t *FinancialHealthAnalyzer) Execute(_ context.Context, input map[string]string) (string, error) {
	rng := rand.New(rand.NewSource(42))
	suppliers := []string{"AlphaManufacturing", "BetaComponents", "GammaLogistics"}
	n := len(suppliers)
	if input["top_n"] != "" {
		fmt.Sscanf(input["top_n"], "%d", &n)
	}
	result := "Financial Health Analysis:\n"
	for i := 0; i < n && i < len(suppliers); i++ {
		zScore := 1.5 + rng.Float64()*3.0
		risk := "SAFE"
		if zScore < 1.81 {
			risk = "DISTRESS"
		} else if zScore < 2.99 {
			risk = "GREY ZONE"
		}
		result += fmt.Sprintf("  %s: Z-Score=%.2f [%s], D/E=%.1fx, Current Ratio=%.2f\n",
			suppliers[i], zScore, risk, 0.5+rng.Float64()*2, 1.0+rng.Float64()*2)
	}
	return result, nil
}

// ---------------------------------------------------------------------------
// GeopoliticalRiskMapper
// ---------------------------------------------------------------------------

type GeopoliticalRiskMapper struct{}

func NewGeopoliticalRiskMapper() *GeopoliticalRiskMapper { return &GeopoliticalRiskMapper{} }
func (t *GeopoliticalRiskMapper) Name() string            { return "GeopoliticalRiskMapper" }
func (t *GeopoliticalRiskMapper) Description() string {
	return "Maps trade corridor risk scores based on sanctions, tariffs, and conflict exposure."
}
func (t *GeopoliticalRiskMapper) Execute(_ context.Context, input map[string]string) (string, error) {
	return fmt.Sprintf(`Geopolitical Risk Map (regions: %s):
  East Asia corridor: Risk=72/100 (tariff escalation, strait tension)
  SE Asia corridor:   Risk=45/100 (stable, minor regulatory risk)
  EU corridor:        Risk=38/100 (energy cost pressure)
  Middle East:        Risk=81/100 (conflict proximity, Suez variability)
  Latin America:      Risk=29/100 (stable, growing capacity)`, input["regions"]), nil
}

// ---------------------------------------------------------------------------
// InventoryProjector
// ---------------------------------------------------------------------------

type InventoryProjector struct{}

func NewInventoryProjector() *InventoryProjector { return &InventoryProjector{} }
func (t *InventoryProjector) Name() string        { return "InventoryProjector" }
func (t *InventoryProjector) Description() string {
	return "Projects inventory depletion timelines across disruption probability scenarios."
}
func (t *InventoryProjector) Execute(_ context.Context, input map[string]string) (string, error) {
	return fmt.Sprintf(`Inventory Projection (scenarios: %s):
  Current stock:    42 days of supply
  P50 disruption:   Stock-out in 28 days (reorder recommended NOW)
  P90 disruption:   Stock-out in 14 days (emergency procurement required)
  P99 disruption:   Stock-out in 7 days (air-freight + spot market activation)
  SKUs at risk:     137 of 2,841 total SKUs (4.8%%)
  Revenue at risk:  ~$14.2M over next 90 days under P90 scenario`, input["scenarios"]), nil
}
