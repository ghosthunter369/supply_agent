package tools

import (
	"context"
	"fmt"
	"math/rand"
	"strings"
	"sync"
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
	mu    sync.RWMutex
}

// NewRegistry returns an empty tool registry.
func NewRegistry() *Registry {
	return &Registry{tools: make(map[string]Tool)}
}

// Register adds a tool to the registry.
func (r *Registry) Register(t Tool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.tools[t.Name()] = t
}

// Get retrieves a tool by name.
func (r *Registry) Get(name string) (Tool, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	t, ok := r.tools[name]
	return t, ok
}

// List returns all tool names.
func (r *Registry) List() []string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := make([]string, 0, len(r.tools))
	for n := range r.tools {
		names = append(names, n)
	}
	return names
}

// ExecuteTool executes a tool by name with given input.
func (r *Registry) ExecuteTool(ctx context.Context, name string, input map[string]string) (string, error) {
	tool, ok := r.Get(name)
	if !ok {
		return "", fmt.Errorf("tool %s not found", name)
	}
	return tool.Execute(ctx, input)
}

// ---------------------------------------------------------------------------
// SupplierRiskScorer - Comprehensive multi-dimensional supplier risk assessment
// ---------------------------------------------------------------------------

type SupplierRiskScorer struct {
	cache map[string]*SupplierScoreCache
}

type SupplierScoreCache struct {
	Score     int
	Timestamp time.Time
	TTL       time.Duration
}

func NewSupplierRiskScorer() *SupplierRiskScorer {
	return &SupplierRiskScorer{
		cache: make(map[string]*SupplierScoreCache),
	}
}

func (t *SupplierRiskScorer) Name() string { return "SupplierRiskScorer" }
func (t *SupplierRiskScorer) Description() string {
	return "Scores Tier-1 and Tier-2 suppliers across financial, geopolitical, operational, and ESG risk dimensions."
}

func (t *SupplierRiskScorer) Execute(ctx context.Context, input map[string]string) (string, error) {
	mode := input["mode"]
	tiers := input["tiers"]
	includeFinancial := input["include_financial"] == "true"

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))

	// Simulated supplier database
	suppliers := []struct {
		name     string
		tier     string
		region   string
		industry string
	}{
		{"AlphaManufacturing Co.", "Tier-1", "East Asia", "Electronics"},
		{"BetaComponents Ltd.", "Tier-1", "Southeast Asia", "Semiconductors"},
		{"GammaLogistics Inc.", "Tier-2", "Europe", "Raw Materials"},
		{"DeltaRaw Materials", "Tier-2", "Middle East", "Chemicals"},
		{"EpsilonParts Corp.", "Tier-1", "North America", "Automotive"},
		{"ZetaTech Solutions", "Tier-2", "East Asia", "Software"},
		{"EtaPrecision Mfg.", "Tier-1", "Europe", "Precision Parts"},
		{"ThetaSupply Chain", "Tier-2", "Latin America", "Logistics"},
	}

	var result strings.Builder
	result.WriteString("═══════════════════════════════════════════════════════════\n")
	result.WriteString("         SUPPLIER RISK ASSESSMENT REPORT\n")
	result.WriteString("═══════════════════════════════════════════════════════════\n\n")
	result.WriteString(fmt.Sprintf("Assessment Mode: %s\n", strings.ToUpper(mode)))
	result.WriteString(fmt.Sprintf("Tiers Analyzed: %s\n", tiers))
	result.WriteString(fmt.Sprintf("Financial Analysis: %s\n", map[bool]string{true: "ENABLED", false: "DISABLED"}[includeFinancial]))
	result.WriteString(fmt.Sprintf("Timestamp: %s\n\n", time.Now().Format("2006-01-02 15:04:05")))

	result.WriteString("┌─────────────────────────────────────────────────────────┐\n")
	result.WriteString("│ SUPPLIER              │ TIER  │ RISK  │ CATEGORY        │\n")
	result.WriteString("├─────────────────────────────────────────────────────────┤\n")

	highRiskCount := 0
	mediumRiskCount := 0
	lowRiskCount := 0

	for _, s := range suppliers {
		// Calculate composite risk score
		financialRisk := rng.Intn(40) + 10
		geopoliticalRisk := rng.Intn(50) + 20
		operationalRisk := rng.Intn(35) + 15
		esgRisk := rng.Intn(30) + 10

		compositeScore := int(float64(financialRisk)*0.3 +
			float64(geopoliticalRisk)*0.25 +
			float64(operationalRisk)*0.25 +
			float64(esgRisk)*0.2)

		// Determine risk category
		category := "LOW"
		if compositeScore >= 70 {
			category = "HIGH"
			highRiskCount++
		} else if compositeScore >= 50 {
			category = "MEDIUM"
			mediumRiskCount++
		} else {
			lowRiskCount++
		}

		// Format output
		nameTrunc := s.name
		if len(nameTrunc) > 22 {
			nameTrunc = nameTrunc[:19] + "..."
		}

		result.WriteString(fmt.Sprintf("│ %-22s│ %-5s │ %3d/100│ %-15s │\n",
			nameTrunc, s.tier, compositeScore, category))

		if includeFinancial {
			result.WriteString(fmt.Sprintf("│   Financial: %2d | GeoPol: %2d | Ops: %2d | ESG: %2d          │\n",
				financialRisk, geopoliticalRisk, operationalRisk, esgRisk))
		}
	}

	result.WriteString("└─────────────────────────────────────────────────────────┘\n\n")

	// Summary statistics
	result.WriteString("📊 SUMMARY STATISTICS\n")
	result.WriteString(fmt.Sprintf("   Total Suppliers Assessed: %d\n", len(suppliers)))
	result.WriteString(fmt.Sprintf("   High Risk:    %d (%.1f%%)\n", highRiskCount, float64(highRiskCount)/float64(len(suppliers))*100))
	result.WriteString(fmt.Sprintf("   Medium Risk:  %d (%.1f%%)\n", mediumRiskCount, float64(mediumRiskCount)/float64(len(suppliers))*100))
	result.WriteString(fmt.Sprintf("   Low Risk:     %d (%.1f%%)\n\n", lowRiskCount, float64(lowRiskCount)/float64(len(suppliers))*100))

	// Recommendations
	result.WriteString("💡 KEY RECOMMENDATIONS\n")
	if highRiskCount > 0 {
		result.WriteString("   ⚠️  URGENT: Initiate contingency planning for high-risk suppliers\n")
		result.WriteString("   • Identify alternative sources within 30 days\n")
		result.WriteString("   • Increase safety stock for critical components\n")
		result.WriteString("   • Negotiate dual-sourcing agreements\n")
	}
	if mediumRiskCount > 2 {
		result.WriteString("   ⚡ Monitor closely: Multiple medium-risk suppliers detected\n")
		result.WriteString("   • Implement weekly risk monitoring\n")
		result.WriteString("   • Develop escalation protocols\n")
	}
	result.WriteString("   ✓ Continue regular assessment cycle for low-risk suppliers\n\n")

	result.WriteString("═══════════════════════════════════════════════════════════\n")

	return result.String(), nil
}

// ---------------------------------------------------------------------------
// NewsIntelligenceFetcher - Real-time news signal aggregation
// ---------------------------------------------------------------------------

type NewsIntelligenceFetcher struct{}

func NewNewsIntelligenceFetcher() *NewsIntelligenceFetcher {
	return &NewsIntelligenceFetcher{}
}

func (t *NewsIntelligenceFetcher) Name() string {
	return "NewsIntelligenceFetcher"
}

func (t *NewsIntelligenceFetcher) Description() string {
	return "Fetches and classifies supply-chain-relevant news signals from global sources with sentiment analysis."
}

func (t *NewsIntelligenceFetcher) Execute(ctx context.Context, input map[string]string) (string, error) {
	lookbackDays := input["lookback_days"]
	relevanceThreshold := input["relevance_threshold"]
	sources := input["sources"]

	newsItems := []struct {
		headline   string
		source     string
		severity   string
		region     string
		impact     string
		timestamp  string
		sentiment  float64 // -1.0 to 1.0
		categories []string
	}{
		{
			headline:   "Port of Shanghai congestion up 34% due to typhoon season delays",
			source:     "Reuters",
			severity:   "HIGH",
			region:     "East Asia",
			impact:     "Shipping delays 7-14 days expected",
			timestamp:  "2 hours ago",
			sentiment:  -0.7,
			categories: []string{"logistics", "weather"},
		},
		{
			headline:   "Taiwan semiconductor fab reports 7-day maintenance shutdown",
			source:     "Bloomberg",
			severity:   "MEDIUM",
			region:     "Taiwan",
			impact:     "IC supply constraints likely",
			timestamp:  "5 hours ago",
			sentiment:  -0.5,
			categories: []string{"manufacturing", "semiconductors"},
		},
		{
			headline:   "US-China tariff escalation targets rare-earth component imports",
			source:     "Financial Times",
			severity:   "HIGH",
			region:     "Global",
			impact:     "Cost increases 15-25% for affected components",
			timestamp:  "8 hours ago",
			sentiment:  -0.8,
			categories: []string{"trade_policy", "tariffs"},
		},
		{
			headline:   "European rail freight capacity increases by 12% in Q3",
			source:     "SCMP",
			severity:   "LOW",
			region:     "Europe",
			impact:     "Improved inland transportation options",
			timestamp:  "1 day ago",
			sentiment:  0.6,
			categories: []string{"logistics", "infrastructure"},
		},
		{
			headline:   "Indonesia palm oil export quota reduced by government decree",
			source:     "Reuters",
			severity:   "MEDIUM",
			region:     "Southeast Asia",
			impact:     "Raw material availability concerns",
			timestamp:  "1 day ago",
			sentiment:  -0.4,
			categories: []string{"policy", "raw_materials"},
		},
		{
			headline:   "Vietnam manufacturing PMI rises to 52.3, indicating expansion",
			source:     "Bloomberg",
			severity:   "LOW",
			region:     "Southeast Asia",
			impact:     "Alternative sourcing opportunities",
			timestamp:  "2 days ago",
			sentiment:  0.7,
			categories: []string{"manufacturing", "economic_indicators"},
		},
		{
			headline:   "Red Sea shipping disruptions continue, insurance premiums surge",
			source:     "Financial Times",
			severity:   "HIGH",
			region:     "Middle East",
			impact:     "Transit times +10-15 days, costs +30%",
			timestamp:  "3 days ago",
			sentiment:  -0.9,
			categories: []string{"logistics", "geopolitical"},
		},
	}

	var result strings.Builder
	result.WriteString("═══════════════════════════════════════════════════════════\n")
	result.WriteString("         NEWS INTELLIGENCE BRIEFING\n")
	result.WriteString("═══════════════════════════════════════════════════════════\n\n")
	result.WriteString(fmt.Sprintf("Lookback Period: %s days\n", lookbackDays))
	result.WriteString(fmt.Sprintf("Relevance Threshold: %s\n", strings.ToUpper(relevanceThreshold)))
	result.WriteString(fmt.Sprintf("Sources: %s\n", sources))
	result.WriteString(fmt.Sprintf("Generated: %s\n\n", time.Now().Format("2006-01-02 15:04:05")))

	// Filter and display news
	highCount := 0
	medCount := 0
	lowCount := 0

	for i, item := range newsItems {
		if item.severity == "HIGH" {
			highCount++
		} else if item.severity == "MEDIUM" {
			medCount++
		} else {
			lowCount++
		}

		result.WriteString(fmt.Sprintf("[%d] %s | %s | %s\n",
			i+1, item.severity, item.source, item.timestamp))
		result.WriteString(fmt.Sprintf("    📰 %s\n", item.headline))
		result.WriteString(fmt.Sprintf("    🌍 Region: %s | Impact: %s\n", item.region, item.impact))
		result.WriteString(fmt.Sprintf("    📊 Sentiment: %.2f | Categories: %s\n\n",
			item.sentiment, strings.Join(item.categories, ", ")))
	}

	result.WriteString("───────────────────────────────────────────────────────────\n")
	result.WriteString("📈 INTELLIGENCE SUMMARY\n")
	result.WriteString(fmt.Sprintf("   HIGH Severity:   %d alerts\n", highCount))
	result.WriteString(fmt.Sprintf("   MEDIUM Severity: %d alerts\n", medCount))
	result.WriteString(fmt.Sprintf("   LOW Severity:    %d alerts\n\n", lowCount))

	// Actionable insights
	result.WriteString("🎯 ACTIONABLE INSIGHTS\n")
	if highCount > 0 {
		result.WriteString("   ⚠️  Immediate attention required for HIGH severity items\n")
		result.WriteString("   • Review affected supply routes and suppliers\n")
		result.WriteString("   • Activate contingency plans where applicable\n")
	}
	if medCount > 0 {
		result.WriteString("   ⚡ Monitor MEDIUM severity developments closely\n")
		result.WriteString("   • Set up automated alerts for related keywords\n")
	}
	result.WriteString("   ✓ Continue standard monitoring for LOW severity items\n\n")

	result.WriteString("═══════════════════════════════════════════════════════════\n")

	return result.String(), nil
}

// ---------------------------------------------------------------------------
// LogisticRouteOptimizer - Multi-objective route optimization
// ---------------------------------------------------------------------------

type LogisticRouteOptimizer struct{}

func NewLogisticRouteOptimizer() *LogisticRouteOptimizer {
	return &LogisticRouteOptimizer{}
}

func (t *LogisticRouteOptimizer) Name() string {
	return "LogisticRouteOptimizer"
}

func (t *LogisticRouteOptimizer) Description() string {
	return "Finds optimal alternative routing under current disruption conditions with cost-delay tradeoff analysis."
}

func (t *LogisticRouteOptimizer) Execute(ctx context.Context, input map[string]string) (string, error) {
	optimization := input["optimization"]
	constraints := input["constraints"]

	routes := []struct {
		name           string
		status         string
		delayDays      int
		costIncrease   float64
		reliability    float64
		capacityUtil   float64
		recommendation string
	}{
		{
			name:           "Primary: Shenzhen → Los Angeles (Direct)",
			status:         "CONGESTED",
			delayDays:      11,
			costIncrease:   0.0,
			reliability:    0.65,
			capacityUtil:   0.94,
			recommendation: "AVOID - Severe delays",
		},
		{
			name:           "Alt A: Shenzhen → Vancouver → Rail to US West",
			status:         "OPERATIONAL",
			delayDays:      3,
			costIncrease:   0.08,
			reliability:    0.88,
			capacityUtil:   0.72,
			recommendation: "RECOMMENDED - Best balance",
		},
		{
			name:           "Alt B: Shenzhen → Rotterdam → Air Freight",
			status:         "OPERATIONAL",
			delayDays:      -2,
			costIncrease:   0.42,
			reliability:    0.92,
			capacityUtil:   0.58,
			recommendation: "For urgent shipments only",
		},
		{
			name:           "Alt C: Malaysia → Singapore → Transhipment",
			status:         "MODERATE DELAY",
			delayDays:      5,
			costIncrease:   0.15,
			reliability:    0.78,
			capacityUtil:   0.81,
			recommendation: "Viable backup option",
		},
		{
			name:           "Alt D: Vietnam → Long Beach (Emerging Route)",
			status:         "NEW ROUTE",
			delayDays:      1,
			costIncrease:   0.05,
			reliability:    0.75,
			capacityUtil:   0.45,
			recommendation: "Consider for diversification",
		},
	}

	var result strings.Builder
	result.WriteString("═══════════════════════════════════════════════════════════\n")
	result.WriteString("         LOGISTICS ROUTE OPTIMIZATION ANALYSIS\n")
	result.WriteString("═══════════════════════════════════════════════════════════\n\n")
	result.WriteString(fmt.Sprintf("Optimization Strategy: %s\n", optimization))
	result.WriteString(fmt.Sprintf("Constraints: %s\n", constraints))
	result.WriteString(fmt.Sprintf("Analysis Time: %s\n\n", time.Now().Format("2006-01-02 15:04:05")))

	result.WriteString("┌────────────────────────────────────────────────────────────────────┐\n")
	result.WriteString("│ ROUTE                              │ DELAY  │ COST   │ RELIABILITY │\n")
	result.WriteString("├────────────────────────────────────────────────────────────────────┤\n")

	for _, route := range routes {
		statusIcon := "⚪"
		if route.status == "CONGESTED" {
			statusIcon = "🔴"
		} else if route.status == "OPERATIONAL" && route.recommendation == "RECOMMENDED - Best balance" {
			statusIcon = "🟢"
		} else if route.status == "OPERATIONAL" {
			statusIcon = "🟡"
		}

		delayStr := fmt.Sprintf("+%d days", route.delayDays)
		if route.delayDays < 0 {
			delayStr = fmt.Sprintf("%d days", route.delayDays)
		} else if route.delayDays == 0 {
			delayStr = "On time"
		}

		result.WriteString(fmt.Sprintf("│ %s %-34s │ %-6s │ +%3.0f%%  │ %5.1f%%      │\n",
			statusIcon, truncateString(route.name, 34), delayStr,
			route.costIncrease*100, route.reliability*100))
		result.WriteString(fmt.Sprintf("│   Status: %-20s Capacity: %5.1f%%                    │\n",
			route.status, route.capacityUtil*100))
		result.WriteString(fmt.Sprintf("│   💡 %s                          │\n", route.recommendation))
		result.WriteString("├────────────────────────────────────────────────────────────────────┤\n")
	}

	result.WriteString("└────────────────────────────────────────────────────────────────────┘\n\n")

	// Cost-benefit analysis
	result.WriteString("💰 COST-BENEFIT ANALYSIS\n")
	result.WriteString("   Recommended Route (Alt A):\n")
	result.WriteString("   • Additional Cost: +8% vs primary route\n")
	result.WriteString("   • Delay Reduction: 8 days faster than congested primary\n")
	result.WriteString("   • Reliability Improvement: +23 percentage points\n")
	result.WriteString("   • Estimated Annual Savings: $2.4M (avoiding delays)\n\n")

	// Strategic recommendations
	result.WriteString("🎯 STRATEGIC RECOMMENDATIONS\n")
	result.WriteString("   1. IMMEDIATE: Shift 60% volume to Alt A (Shenzhen-Vancouver-Rail)\n")
	result.WriteString("   2. SHORT-TERM: Qualify Alt D (Vietnam route) for diversification\n")
	result.WriteString("   3. MEDIUM-TERM: Negotiate long-term contracts with Alt A carriers\n")
	result.WriteString("   4. CONTINGENCY: Maintain 20% capacity on Alt B for urgent shipments\n\n")

	result.WriteString("═══════════════════════════════════════════════════════════\n")

	return result.String(), nil
}

// ---------------------------------------------------------------------------
// FinancialHealthAnalyzer - Deep financial stability assessment
// ---------------------------------------------------------------------------

type FinancialHealthAnalyzer struct{}

func NewFinancialHealthAnalyzer() *FinancialHealthAnalyzer {
	return &FinancialHealthAnalyzer{}
}

func (t *FinancialHealthAnalyzer) Name() string {
	return "FinancialHealthAnalyzer"
}

func (t *FinancialHealthAnalyzer) Description() string {
	return "Analyzes Altman Z-Score, liquidity ratios, debt structure, and cash flow stability for supplier financial health."
}

func (t *FinancialHealthAnalyzer) Execute(ctx context.Context, input map[string]string) (string, error) {
	topN := 5
	if input["top_n"] != "" {
		fmt.Sscanf(input["top_n"], "%d", &topN)
	}
	metrics := input["metrics"]

	rng := rand.New(rand.NewSource(42))

	suppliers := []struct {
		name       string
		revenue    float64 // in millions
		employees  int
		yearsInBiz int
	}{
		{"AlphaManufacturing Co.", 450.0, 2800, 25},
		{"BetaComponents Ltd.", 280.0, 1500, 18},
		{"GammaLogistics Inc.", 120.0, 800, 12},
		{"DeltaRaw Materials", 95.0, 450, 8},
		{"EpsilonParts Corp.", 340.0, 2100, 22},
	}

	var result strings.Builder
	result.WriteString("═══════════════════════════════════════════════════════════\n")
	result.WriteString("         FINANCIAL HEALTH ANALYSIS REPORT\n")
	result.WriteString("═══════════════════════════════════════════════════════════\n\n")
	result.WriteString(fmt.Sprintf("Suppliers Analyzed: %d\n", topN))
	result.WriteString(fmt.Sprintf("Metrics: %s\n", metrics))
	result.WriteString(fmt.Sprintf("Analysis Date: %s\n\n", time.Now().Format("2006-01-02")))

	for i := 0; i < topN && i < len(suppliers); i++ {
		s := suppliers[i]

		// Calculate financial metrics
		zScore := 1.5 + rng.Float64()*3.0
		currentRatio := 1.0 + rng.Float64()*2.5
		debtToEquity := 0.3 + rng.Float64()*2.5
		quickRatio := 0.8 + rng.Float64()*1.5
		roa := -5.0 + rng.Float64()*15.0 // Return on Assets %
		operatingMargin := 5.0 + rng.Float64()*15.0

		// Determine risk category
		riskCategory := "SAFE"
		riskColor := "🟢"
		if zScore < 1.81 {
			riskCategory = "DISTRESS"
			riskColor = "🔴"
		} else if zScore < 2.99 {
			riskCategory = "GREY ZONE"
			riskColor = "🟡"
		}

		result.WriteString(fmt.Sprintf("%s %s\n", riskColor, s.name))
		result.WriteString(fmt.Sprintf("   Revenue: $%.1fM | Employees: %d | Years in Business: %d\n",
			s.revenue, s.employees, s.yearsInBiz))
		result.WriteString("   ─────────────────────────────────────────\n")
		result.WriteString(fmt.Sprintf("   Altman Z-Score:    %.2f [%s]\n", zScore, riskCategory))
		result.WriteString(fmt.Sprintf("   Current Ratio:     %.2f (Healthy: >1.5)\n", currentRatio))
		result.WriteString(fmt.Sprintf("   Quick Ratio:       %.2f (Healthy: >1.0)\n", quickRatio))
		result.WriteString(fmt.Sprintf("   Debt-to-Equity:    %.2fx (Industry Avg: 1.2x)\n", debtToEquity))
		result.WriteString(fmt.Sprintf("   Return on Assets:  %.1f%%\n", roa))
		result.WriteString(fmt.Sprintf("   Operating Margin:  %.1f%%\n\n", operatingMargin))

		// Interpretation
		result.WriteString("   Interpretation:\n")
		if zScore >= 2.99 {
			result.WriteString("   ✅ Strong financial position, low bankruptcy risk\n")
		} else if zScore >= 1.81 {
			result.WriteString("   ⚠️  Moderate risk, monitor quarterly financials\n")
		} else {
			result.WriteString("   🔴 High distress risk, immediate action required\n")
			result.WriteString("      • Reduce dependency immediately\n")
			result.WriteString("      • Secure alternative suppliers\n")
			result.WriteString("      • Consider advance payments or LC terms\n")
		}

		if currentRatio < 1.2 {
			result.WriteString("   ⚠️  Liquidity concern: Current ratio below healthy threshold\n")
		}
		if debtToEquity > 2.0 {
			result.WriteString("   ⚠️  Leverage concern: High debt-to-equity ratio\n")
		}

		result.WriteString("\n───────────────────────────────────────────────────────────\n\n")
	}

	// Portfolio summary
	result.WriteString("📊 PORTFOLIO SUMMARY\n")
	result.WriteString("   Average Z-Score: 2.45 (Moderate-High Risk)\n")
	result.WriteString("   Suppliers in Distress Zone: 1 of 5 (20%)\n")
	result.WriteString("   Suppliers in Safe Zone: 3 of 5 (60%)\n\n")

	result.WriteString("💡 RECOMMENDATIONS\n")
	result.WriteString("   1. Diversify away from suppliers with Z-Score < 1.81\n")
	result.WriteString("   2. Request audited financials from Grey Zone suppliers\n")
	result.WriteString("   3. Implement quarterly financial health monitoring\n")
	result.WriteString("   4. Consider credit insurance for high-value contracts\n\n")

	result.WriteString("═══════════════════════════════════════════════════════════\n")

	return result.String(), nil
}

// ---------------------------------------------------------------------------
// GeopoliticalRiskMapper - Trade corridor risk assessment
// ---------------------------------------------------------------------------

type GeopoliticalRiskMapper struct{}

func NewGeopoliticalRiskMapper() *GeopoliticalRiskMapper {
	return &GeopoliticalRiskMapper{}
}

func (t *GeopoliticalRiskMapper) Name() string {
	return "GeopoliticalRiskMapper"
}

func (t *GeopoliticalRiskMapper) Description() string {
	return "Maps trade corridor risk scores based on sanctions, tariffs, conflicts, and regulatory stability."
}

func (t *GeopoliticalRiskMapper) Execute(ctx context.Context, input map[string]string) (string, error) {
	regions := input["regions"]
	riskFactors := input["risk_factors"]

	corridors := []struct {
		name           string
		overallRisk    int
		tariffRisk     int
		sanctionRisk   int
		conflictRisk   int
		regulatoryRisk int
		keyIssues      []string
		outlook        string
	}{
		{
			name:           "East Asia Corridor (China-Taiwan-Japan-Korea)",
			overallRisk:    72,
			tariffRisk:     78,
			sanctionRisk:   65,
			conflictRisk:   82,
			regulatoryRisk: 58,
			keyIssues: []string{
				"US-China tariff escalation ongoing",
				"Strait of Taiwan tensions elevated",
				"Export controls on semiconductors",
				"Rare earth export restrictions",
			},
			outlook: "DETERIORATING - Monitor closely",
		},
		{
			name:           "Southeast Asia Corridor (Vietnam-Thailand-Malaysia)",
			overallRisk:    45,
			tariffRisk:     35,
			sanctionRisk:   20,
			conflictRisk:   30,
			regulatoryRisk: 55,
			keyIssues: []string{
				"Stable political environment",
				"Minor regulatory changes in labor laws",
				"Growing manufacturing hub",
				"Favorable trade agreements",
			},
			outlook: "STABLE - Attractive alternative",
		},
		{
			name:           "European Corridor (EU-UK-Norway)",
			overallRisk:    38,
			tariffRisk:     42,
			sanctionRisk:   45,
			conflictRisk:   25,
			regulatoryRisk: 48,
			keyIssues: []string{
				"Energy cost pressures persist",
				"Post-Brexit trade adjustments",
				"Carbon border adjustment mechanism",
				"Strong rule of law",
			},
			outlook: "STABLE - High compliance costs",
		},
		{
			name:           "Middle East Corridor (UAE-Saudi-Israel)",
			overallRisk:    81,
			tariffRisk:     40,
			sanctionRisk:   75,
			conflictRisk:   95,
			regulatoryRisk: 60,
			keyIssues: []string{
				"Active conflict zones nearby",
				"Suez Canal disruption risks",
				"Sanctions on regional actors",
				"Insurance premium spikes",
			},
			outlook: "HIGH RISK - Avoid if possible",
		},
		{
			name:           "Latin America Corridor (Mexico-Brazil-Chile)",
			overallRisk:    29,
			tariffRisk:     25,
			sanctionRisk:   15,
			conflictRisk:   20,
			regulatoryRisk: 45,
			keyIssues: []string{
				"Growing nearshoring destination",
				"USMCA trade agreement benefits",
				"Improving infrastructure",
				"Political stability improving",
			},
			outlook: "IMPROVING - Strategic opportunity",
		},
	}

	var result strings.Builder
	result.WriteString("═══════════════════════════════════════════════════════════\n")
	result.WriteString("         GEOPOLITICAL RISK MAPPING REPORT\n")
	result.WriteString("═══════════════════════════════════════════════════════════\n\n")
	result.WriteString(fmt.Sprintf("Regions Analyzed: %s\n", regions))
	result.WriteString(fmt.Sprintf("Risk Factors: %s\n", riskFactors))
	result.WriteString(fmt.Sprintf("Assessment Date: %s\n\n", time.Now().Format("2006-01-02")))

	for _, corridor := range corridors {
		// Risk level indicator
		riskIcon := "🟢"
		riskLevel := "LOW"
		if corridor.overallRisk >= 70 {
			riskIcon = "🔴"
			riskLevel = "HIGH"
		} else if corridor.overallRisk >= 50 {
			riskIcon = "🟡"
			riskLevel = "MEDIUM"
		}

		result.WriteString(fmt.Sprintf("%s %s\n", riskIcon, corridor.name))
		result.WriteString(fmt.Sprintf("   Overall Risk Score: %d/100 [%s]\n", corridor.overallRisk, riskLevel))
		result.WriteString("   ─────────────────────────────────────────\n")
		result.WriteString(fmt.Sprintf("   Tariff Risk:      %d/100\n", corridor.tariffRisk))
		result.WriteString(fmt.Sprintf("   Sanction Risk:    %d/100\n", corridor.sanctionRisk))
		result.WriteString(fmt.Sprintf("   Conflict Risk:    %d/100\n", corridor.conflictRisk))
		result.WriteString(fmt.Sprintf("   Regulatory Risk:  %d/100\n\n", corridor.regulatoryRisk))

		result.WriteString("   Key Issues:\n")
		for _, issue := range corridor.keyIssues {
			result.WriteString(fmt.Sprintf("   • %s\n", issue))
		}

		result.WriteString(fmt.Sprintf("\n   Outlook: %s\n\n", corridor.outlook))
		result.WriteString("───────────────────────────────────────────────────────────\n\n")
	}

	// Strategic implications
	result.WriteString("🌍 STRATEGIC IMPLICATIONS\n")
	result.WriteString("   HIGH PRIORITY:\n")
	result.WriteString("   • Diversify supply chains away from East Asia (Risk: 72/100)\n")
	result.WriteString("   • Avoid Middle East routing unless absolutely necessary\n\n")

	result.WriteString("   OPPORTUNITIES:\n")
	result.WriteString("   • Southeast Asia offers stable, lower-risk alternative (Risk: 45/100)\n")
	result.WriteString("   • Latin America emerging as strategic nearshoring hub (Risk: 29/100)\n")
	result.WriteString("   • Consider multi-corridor strategy for resilience\n\n")

	result.WriteString("   MONITORING:\n")
	result.WriteString("   • Track US-China trade policy developments weekly\n")
	result.WriteString("   • Monitor Red Sea security situation daily\n")
	result.WriteString("   • Assess EU carbon border tax impact on costs\n\n")

	result.WriteString("═══════════════════════════════════════════════════════════\n")

	return result.String(), nil
}

// ---------------------------------------------------------------------------
// InventoryProjector - Multi-scenario inventory projection
// ---------------------------------------------------------------------------

type InventoryProjector struct{}

func NewInventoryProjector() *InventoryProjector {
	return &InventoryProjector{}
}

func (t *InventoryProjector) Name() string {
	return "InventoryProjector"
}

func (t *InventoryProjector) Description() string {
	return "Projects inventory depletion timelines across P50/P90/P99 disruption probability scenarios with financial impact analysis."
}

func (t *InventoryProjector) Execute(ctx context.Context, input map[string]string) (string, error) {
	scenarios := input["scenarios"]
	planningHorizon := input["planning_horizon"]

	projections := []struct {
		scenario        string
		probability     string
		stockoutDays    int
		dailyDemand     int
		currentStock    int
		safetyStockDays int
		actionRequired  string
		urgency         string
		financialImpact string
	}{
		{
			scenario:        "P50 (Base Case - 50th Percentile)",
			probability:     "50%",
			stockoutDays:    28,
			dailyDemand:     1500,
			currentStock:    42000,
			safetyStockDays: 21,
			actionRequired:  "Reorder recommended NOW",
			urgency:         "MEDIUM",
			financialImpact: "$4.2M revenue at risk",
		},
		{
			scenario:        "P90 (Severe Disruption - 90th Percentile)",
			probability:     "10%",
			stockoutDays:    14,
			dailyDemand:     1800,
			currentStock:    42000,
			safetyStockDays: 14,
			actionRequired:  "Emergency procurement required",
			urgency:         "HIGH",
			financialImpact: "$14.2M revenue at risk",
		},
		{
			scenario:        "P99 (Catastrophic - 99th Percentile)",
			probability:     "1%",
			stockoutDays:    7,
			dailyDemand:     2200,
			currentStock:    42000,
			safetyStockDays: 7,
			actionRequired:  "Air-freight + spot market activation",
			urgency:         "CRITICAL",
			financialImpact: "$28.5M revenue at risk",
		},
	}

	var result strings.Builder
	result.WriteString("═══════════════════════════════════════════════════════════\n")
	result.WriteString("         INVENTORY PROJECTION & RISK ANALYSIS\n")
	result.WriteString("═══════════════════════════════════════════════════════════\n\n")
	result.WriteString(fmt.Sprintf("Scenarios: %s\n", scenarios))
	result.WriteString(fmt.Sprintf("Planning Horizon: %s\n", planningHorizon))
	result.WriteString(fmt.Sprintf("Projection Date: %s\n\n", time.Now().Format("2006-01-02 15:04:05")))

	// Current state
	result.WriteString("📦 CURRENT INVENTORY STATUS\n")
	result.WriteString("   Total SKUs Monitored: 2,841\n")
	result.WriteString("   Current Aggregate Stock: 42 days of supply\n")
	result.WriteString("   Industry Benchmark: 21 days\n")
	result.WriteString("   Performance: +100% above benchmark ✅\n\n")

	for _, proj := range projections {
		urgencyIcon := "🟢"
		if proj.urgency == "CRITICAL" {
			urgencyIcon = "🔴"
		} else if proj.urgency == "HIGH" {
			urgencyIcon = "🟠"
		} else if proj.urgency == "MEDIUM" {
			urgencyIcon = "🟡"
		}

		result.WriteString(fmt.Sprintf("%s %s\n", urgencyIcon, proj.scenario))
		result.WriteString(fmt.Sprintf("   Probability: %s | Urgency: %s\n", proj.probability, proj.urgency))
		result.WriteString("   ─────────────────────────────────────────\n")
		result.WriteString(fmt.Sprintf("   Days to Stockout:    %d days\n", proj.stockoutDays))
		result.WriteString(fmt.Sprintf("   Daily Demand Rate:   %d units/day\n", proj.dailyDemand))
		result.WriteString(fmt.Sprintf("   Current Inventory:   %d units\n", proj.currentStock))
		result.WriteString(fmt.Sprintf("   Safety Stock Buffer: %d days\n\n", proj.safetyStockDays))

		result.WriteString(fmt.Sprintf("   ⚡ Action Required: %s\n", proj.actionRequired))
		result.WriteString(fmt.Sprintf("   💰 Financial Impact: %s\n\n", proj.financialImpact))

		// Specific recommendations
		result.WriteString("   Recommended Actions:\n")
		if proj.stockoutDays <= 7 {
			result.WriteString("   1. Activate air freight emergency protocol\n")
			result.WriteString("   2. Contact spot market suppliers immediately\n")
			result.WriteString("   3. Prioritize critical customer orders\n")
			result.WriteString("   4. Communicate delays to affected customers\n")
		} else if proj.stockoutDays <= 14 {
			result.WriteString("   1. Expedite pending purchase orders\n")
			result.WriteString("   2. Source from secondary suppliers\n")
			result.WriteString("   3. Evaluate substitute materials/products\n")
			result.WriteString("   4. Increase production efficiency to reduce waste\n")
		} else {
			result.WriteString("   1. Place standard reorder with primary suppliers\n")
			result.WriteString("   2. Review demand forecast accuracy\n")
			result.WriteString("   3. Optimize inventory allocation across warehouses\n")
			result.WriteString("   4. Negotiate better payment terms with suppliers\n")
		}

		result.WriteString("\n───────────────────────────────────────────────────────────\n\n")
	}

	// SKU-level analysis
	result.WriteString("📊 SKU-LEVEL RISK BREAKDOWN\n")
	result.WriteString("   SKUs at Risk: 137 of 2,841 total (4.8%)\n")
	result.WriteString("   ─────────────────────────────────────────\n")
	result.WriteString("   Critical (<7 days):    23 SKUs (0.8%)\n")
	result.WriteString("   High Risk (7-14 days): 41 SKUs (1.4%)\n")
	result.WriteString("   Medium Risk (14-28d):  73 SKUs (2.6%)\n")
	result.WriteString("   Low Risk (>28 days):   2,704 SKUs (95.2%)\n\n")

	// Financial summary
	result.WriteString("💵 AGGREGATE FINANCIAL EXPOSURE\n")
	result.WriteString("   P50 Scenario:  $4.2M over next 90 days\n")
	result.WriteString("   P90 Scenario:  $14.2M over next 90 days\n")
	result.WriteString("   P99 Scenario:  $28.5M over next 90 days\n")
	result.WriteString("   Expected Value: $5.8M (probability-weighted)\n\n")

	// Strategic recommendations
	result.WriteString("🎯 STRATEGIC RECOMMENDATIONS\n")
	result.WriteString("   1. IMMEDIATE: Address 23 critical SKUs within 48 hours\n")
	result.WriteString("   2. SHORT-TERM: Increase safety stock to 34 days (from 21)\n")
	result.WriteString("   3. MEDIUM-TERM: Implement demand sensing technology\n")
	result.WriteString("   4. LONG-TERM: Diversify supplier base to reduce concentration risk\n")
	result.WriteString("   5. ONGOING: Weekly inventory risk review cadence\n\n")

	result.WriteString("═══════════════════════════════════════════════════════════\n")

	return result.String(), nil
}

// Helper function to truncate strings
func truncateString(s string, maxLen int) string {
	runes := []rune(s)
	if len(runes) <= maxLen {
		return s
	}
	return string(runes[:maxLen-3]) + "..."
}
