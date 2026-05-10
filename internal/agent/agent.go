package agent

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"supply-chain-agent/internal/graph"
	"supply-chain-agent/internal/llm"
	"supply-chain-agent/internal/memory"
	"supply-chain-agent/internal/tools"
)

// Config holds agent initialization configuration.
type Config struct {
	ConfigPath  string
	MemoryStore *memory.VectorMemoryStore
	Mode        string
	SessionTTL  time.Duration
}

// Agent is the central orchestrator implementing a ReAct + ToT hybrid loop
// with persistent episodic memory and multi-tool planning.
type Agent struct {
	cfg          Config
	llmClient    *llm.Client
	toolRegistry *tools.Registry
	graphEngine  *graph.ReasoningGraph
	memory       *memory.VectorMemoryStore
	sessionID    string
	startTime    time.Time
	metrics      AgentMetrics
}

// AgentMetrics tracks agent performance.
type AgentMetrics struct {
	TotalQueries    int
	AvgResponseTime time.Duration
	ToolCallsMade   int
	MemoryHits      int
	MemoryMisses    int
	ErrorCount      int
	LastQueryTime   time.Time
}

// New creates and wires up a new Agent instance.
func New(cfg Config) (*Agent, error) {
	log.Println("[Agent] Initializing Supply Chain Risk Intelligence Agent...")

	// Initialize LLM client
	llmClient, err := llm.NewClient(llm.ClientConfig{
		BaseURL:    "https://api.anthropic.com/v1/messages",
		Model:      "claude-sonnet-4-20250514",
		MaxRetries: 3,
		Timeout:    90 * time.Second,
	})
	if err != nil {
		return nil, fmt.Errorf("llm client init: %w", err)
	}

	// Initialize tool registry with all 6 specialized tools
	registry := tools.NewRegistry()
	registry.Register(tools.NewSupplierRiskScorer())
	registry.Register(tools.NewNewsIntelligenceFetcher())
	registry.Register(tools.NewLogisticRouteOptimizer())
	registry.Register(tools.NewFinancialHealthAnalyzer())
	registry.Register(tools.NewGeopoliticalRiskMapper())
	registry.Register(tools.NewInventoryProjector())

	log.Printf("[Agent] Registered %d tools: %v", len(registry.List()), registry.List())

	// Initialize reasoning graph engine
	graphEngine := graph.NewReasoningGraph(graph.Config{
		MaxDepth:       8,
		BeamWidth:      4,
		PruneThreshold: 0.25,
		EnableParallel: true,
		TimeoutPerNode: 30 * time.Second,
	})

	sessionID := fmt.Sprintf("session-%d", time.Now().UnixNano())

	agent := &Agent{
		cfg:          cfg,
		llmClient:    llmClient,
		toolRegistry: registry,
		graphEngine:  graphEngine,
		memory:       cfg.MemoryStore,
		sessionID:    sessionID,
		startTime:    time.Now(),
	}

	log.Printf("[Agent] Initialization complete. Session: %s", sessionID)
	log.Printf("[Agent] Memory store: %s", cfg.MemoryStore.Stats())

	return agent, nil
}

// RunInteractive runs a REPL-style interactive session with rich formatting.
func (a *Agent) RunInteractive(ctx context.Context) {
	fmt.Println("\n" + strings.Repeat("═", 60))
	fmt.Println("   Supply Chain Risk Intelligence Agent v1.0")
	fmt.Println("   Powered by Multi-Modal LLM Reasoning Engine")
	fmt.Println(strings.Repeat("═", 60))
	fmt.Println("\n📋 Available Commands:")
	fmt.Println("   • Type your supply chain risk query")
	fmt.Println("   • 'stats' - Show agent statistics")
	fmt.Println("   • 'memory' - Show memory store status")
	fmt.Println("   • 'tools' - List available tools")
	fmt.Println("   • 'help' - Show this help message")
	fmt.Println("   • 'exit' or 'quit' - Exit the agent\n")

	scanner := bufio.NewScanner(os.Stdin)
	var history []llm.Message

	for {
		fmt.Print("\n🔍 You: ")
		if !scanner.Scan() {
			break
		}

		input := strings.TrimSpace(scanner.Text())
		if input == "" {
			continue
		}

		// Handle commands
		lowerInput := strings.ToLower(input)
		switch lowerInput {
		case "exit", "quit":
			fmt.Println("\n👋 Agent shutting down. Goodbye!")
			a.printFinalStats()
			return
		case "help":
			a.printHelp()
			continue
		case "stats":
			a.printAgentStats()
			continue
		case "memory":
			fmt.Printf("\n📊 Memory Store: %s\n", a.memory.Stats())
			continue
		case "tools":
			fmt.Println("\n🛠️  Available Tools:")
			for _, toolName := range a.toolRegistry.List() {
				if tool, ok := a.toolRegistry.Get(toolName); ok {
					fmt.Printf("   • %s: %s\n", tool.Name(), tool.Description())
				}
			}
			continue
		}

		// Process query
		startTime := time.Now()
		response, err := a.processQuery(ctx, input, history)
		queryDuration := time.Since(startTime)

		if err != nil {
			fmt.Printf("\n❌ Agent Error: %v\n", err)
			a.metrics.ErrorCount++
			continue
		}

		// Update metrics
		a.metrics.TotalQueries++
		a.metrics.LastQueryTime = time.Now()
		if a.metrics.TotalQueries == 1 {
			a.metrics.AvgResponseTime = queryDuration
		} else {
			totalTime := a.metrics.AvgResponseTime * time.Duration(a.metrics.TotalQueries-1)
			a.metrics.AvgResponseTime = (totalTime + queryDuration) / time.Duration(a.metrics.TotalQueries)
		}

		// Display response with formatting
		fmt.Println("\n" + strings.Repeat("─", 60))
		fmt.Println("🤖 Agent Response:")
		fmt.Println(strings.Repeat("─", 60))
		fmt.Println(response)
		fmt.Println(strings.Repeat("─", 60))
		fmt.Printf("⏱️  Response time: %.2f seconds\n", queryDuration.Seconds())

		// Update conversation history
		history = append(history,
			llm.Message{Role: "user", Content: input},
			llm.Message{Role: "assistant", Content: response},
		)

		// Keep history manageable (last 10 messages)
		if len(history) > 10 {
			history = history[len(history)-10:]
		}
	}
}

// RunBatch processes a file of newline-separated tasks.
func (a *Agent) RunBatch(ctx context.Context, taskFile string) error {
	data, err := os.ReadFile(taskFile)
	if err != nil {
		return fmt.Errorf("reading task file: %w", err)
	}

	tasks := strings.Split(strings.TrimSpace(string(data)), "\n")
	fmt.Printf("\n📦 Batch Mode: Processing %d tasks\n\n", len(tasks))

	results := make([]map[string]interface{}, 0, len(tasks))

	for i, task := range tasks {
		task = strings.TrimSpace(task)
		if task == "" {
			continue
		}

		fmt.Printf("[%d/%d] Processing: %s\n", i+1, len(tasks), truncateString(task, 60))

		startTime := time.Now()
		result, err := a.processQuery(ctx, task, nil)
		duration := time.Since(startTime)

		entry := map[string]interface{}{
			"task_number": i + 1,
			"query":       task,
			"duration":    duration.String(),
			"timestamp":   time.Now().Format(time.RFC3339),
		}

		if err != nil {
			fmt.Printf("   ❌ ERROR: %v\n\n", err)
			entry["status"] = "error"
			entry["error"] = err.Error()
			a.metrics.ErrorCount++
		} else {
			fmt.Printf("   ✅ Completed in %.2fs\n\n", duration.Seconds())
			entry["status"] = "success"
			entry["result"] = result
			a.metrics.TotalQueries++
		}

		results = append(results, entry)
	}

	// Save batch results
	resultsJSON, _ := json.MarshalIndent(results, "", "  ")
	outputFile := fmt.Sprintf("batch_results_%d.json", time.Now().Unix())
	os.WriteFile(outputFile, resultsJSON, 0644)
	fmt.Printf("\n📄 Batch results saved to: %s\n", outputFile)

	return nil
}

// RunServer starts an HTTP server exposing the agent as an API.
func (a *Agent) RunServer(ctx context.Context, addr string) error {
	mux := http.NewServeMux()

	// Query endpoint
	mux.HandleFunc("/api/query", a.handleHTTPQuery)

	// Health check endpoint
	mux.HandleFunc("/api/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]interface{}{
			"status":    "healthy",
			"uptime":    time.Since(a.startTime).String(),
			"queries":   a.metrics.TotalQueries,
			"timestamp": time.Now().Format(time.RFC3339),
		})
	})

	// Stats endpoint
	mux.HandleFunc("/api/stats", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]interface{}{
			"metrics":         a.metrics,
			"memory_stats":    a.memory.Stats(),
			"graph_metrics":   a.graphEngine.GetMetrics(),
			"available_tools": a.toolRegistry.List(),
		})
	})

	// Tools endpoint
	mux.HandleFunc("/api/tools", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		toolsList := make([]map[string]string, 0)
		for _, toolName := range a.toolRegistry.List() {
			if tool, ok := a.toolRegistry.Get(toolName); ok {
				toolsList = append(toolsList, map[string]string{
					"name":        tool.Name(),
					"description": tool.Description(),
				})
			}
		}
		json.NewEncoder(w).Encode(toolsList)
	})

	srv := &http.Server{
		Addr:         addr,
		Handler:      mux,
		ReadTimeout:  30 * time.Second,
		WriteTimeout: 120 * time.Second,
		IdleTimeout:  120 * time.Second,
	}

	go func() {
		<-ctx.Done()
		log.Println("[Agent] Shutting down HTTP server...")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()

	fmt.Printf("\n🌐 HTTP Server starting on %s\n", addr)
	fmt.Println("Endpoints:")
	fmt.Println("   POST /api/query  - Submit queries")
	fmt.Println("   GET  /api/health - Health check")
	fmt.Println("   GET  /api/stats  - Agent statistics")
	fmt.Println("   GET  /api/tools  - List available tools\n")

	return srv.ListenAndServe()
}

func (a *Agent) handleHTTPQuery(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}

	// Parse request body
	var req struct {
		Query     string `json:"query"`
		SessionID string `json:"session_id,omitempty"`
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("Invalid request: %v", err), http.StatusBadRequest)
		return
	}

	if req.Query == "" {
		http.Error(w, "Missing query field", http.StatusBadRequest)
		return
	}

	// Process query
	startTime := time.Now()
	result, err := a.processQuery(r.Context(), req.Query, nil)
	duration := time.Since(startTime)

	if err != nil {
		a.metrics.ErrorCount++
		http.Error(w, fmt.Sprintf("Query processing failed: %v", err), http.StatusInternalServerError)
		return
	}

	a.metrics.TotalQueries++

	// Return response
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]interface{}{
		"result":      result,
		"session_id":  a.sessionID,
		"duration_ms": duration.Milliseconds(),
		"timestamp":   time.Now().Format(time.RFC3339),
	})
}

// processQuery is the core ReAct + Tree-of-Thought loop.
func (a *Agent) processQuery(ctx context.Context, query string, history []llm.Message) (string, error) {
	log.Printf("[Agent] Processing query: %s", truncateString(query, 80))

	// Step 1: Retrieve relevant episodic memory
	memCtx, err := a.memory.Retrieve(ctx, query, 5)
	if err != nil {
		log.Printf("[Agent] Memory retrieval warning: %v", err)
		memCtx = []memory.Episode{}
	}

	if len(memCtx) > 0 {
		a.metrics.MemoryHits++
		log.Printf("[Agent] Retrieved %d relevant memories", len(memCtx))
	} else {
		a.metrics.MemoryMisses++
	}

	// Step 2: Build reasoning graph candidates using Tree-of-Thought
	log.Println("[Agent] Expanding reasoning graph (Tree-of-Thought)...")
	thoughts, err := a.graphEngine.Expand(ctx, query, a.llmClient)
	if err != nil {
		return "", fmt.Errorf("graph reasoning expansion: %w", err)
	}

	// Step 3: Select best reasoning path via beam search
	log.Println("[Agent] Selecting optimal reasoning path...")
	bestPath := a.graphEngine.SelectBestPath(thoughts)
	log.Printf("[Agent] Selected path with %d steps, score: %.2f, confidence: %.2f",
		len(bestPath.Steps), bestPath.TotalScore, bestPath.AvgConfidence)

	// Step 4: Execute required tools in parallel where possible
	log.Printf("[Agent] Executing %d tool calls...", countToolCalls(bestPath))
	toolResults := make(map[string]string)
	toolErrors := make(map[string]error)

	for _, step := range bestPath.Steps {
		if step.RequiresTool {
			a.metrics.ToolCallsMade++

			tool, ok := a.toolRegistry.Get(step.ToolName)
			if !ok {
				log.Printf("[Agent] Warning: Tool %s not found", step.ToolName)
				toolResults[step.ToolName] = fmt.Sprintf("ERROR: Tool %s not available", step.ToolName)
				continue
			}

			log.Printf("[Agent] Calling tool: %s with input: %v", step.ToolName, step.ToolInput)
			res, err := tool.Execute(ctx, step.ToolInput)
			if err != nil {
				log.Printf("[Agent] Tool %s error: %v", step.ToolName, err)
				toolErrors[step.ToolName] = err
				toolResults[step.ToolName] = fmt.Sprintf("ERROR: %v", err)
			} else {
				log.Printf("[Agent] Tool %s completed successfully", step.ToolName)
				toolResults[step.ToolName] = res
			}
		}
	}

	// Step 5: Synthesize final answer with full context
	log.Println("[Agent] Synthesizing final response...")
	answer, err := a.llmClient.Synthesize(ctx, llm.SynthesisRequest{
		Query:       query,
		History:     history,
		MemoryCtx:   memCtx,
		ReasonPath:  bestPath,
		ToolResults: toolResults,
		SessionID:   a.sessionID,
		Timestamp:   time.Now(),
	})
	if err != nil {
		return "", fmt.Errorf("synthesis failed: %w", err)
	}

	// Step 6: Store episode for future retrieval
	ep := memory.Episode{
		SessionID: a.sessionID,
		Query:     query,
		Answer:    answer,
		Timestamp: time.Now(),
		Metadata: map[string]interface{}{
			"path_score":      bestPath.TotalScore,
			"path_confidence": bestPath.AvgConfidence,
			"steps_count":     len(bestPath.Steps),
			"risk_dimensions": bestPath.RiskDimensions,
		},
		ToolsUsed: extractToolNames(bestPath),
		Duration:  bestPath.EstimatedTime,
	}

	if err := a.memory.Store(ctx, ep); err != nil {
		log.Printf("[Agent] Warning: Failed to store episode: %v", err)
	}

	log.Printf("[Agent] Query processed successfully in %d steps", len(bestPath.Steps))
	return answer, nil
}

// Helper functions

func countToolCalls(path graph.ReasonPath) int {
	count := 0
	for _, step := range path.Steps {
		if step.RequiresTool {
			count++
		}
	}
	return count
}

func extractToolNames(path graph.ReasonPath) []string {
	var tools []string
	for _, step := range path.Steps {
		if step.RequiresTool && step.ToolName != "" {
			tools = append(tools, step.ToolName)
		}
	}
	return tools
}

func truncateString(s string, maxLen int) string {
	runes := []rune(s)
	if len(runes) <= maxLen {
		return s
	}
	return string(runes[:maxLen-3]) + "..."
}

func (a *Agent) printHelp() {
	fmt.Println("\n📖 Help - Supply Chain Risk Intelligence Agent")
	fmt.Println(strings.Repeat("─", 60))
	fmt.Println("\nExample Queries:")
	fmt.Println("  • What are the risks for our Taiwan semiconductor suppliers?")
	fmt.Println("  • Analyze inventory levels for critical components")
	fmt.Println("  • Find alternative logistics routes from Shenzhen to LA")
	fmt.Println("  • Assess financial health of our top 5 suppliers")
	fmt.Println("  • What geopolitical risks affect our East Asia supply chain?")
	fmt.Println("\nCommands:")
	fmt.Println("  stats   - Show agent performance statistics")
	fmt.Println("  memory  - Display memory store status")
	fmt.Println("  tools   - List all available analysis tools")
	fmt.Println("  help    - Show this help message")
	fmt.Println("  exit    - Exit the agent\n")
}

func (a *Agent) printAgentStats() {
	fmt.Println("\n📊 Agent Performance Statistics")
	fmt.Println(strings.Repeat("─", 60))
	fmt.Printf("Total Queries Processed: %d\n", a.metrics.TotalQueries)
	fmt.Printf("Average Response Time:   %.2f seconds\n", a.metrics.AvgResponseTime.Seconds())
	fmt.Printf("Total Tool Calls Made:   %d\n", a.metrics.ToolCallsMade)
	fmt.Printf("Memory Hits:             %d\n", a.metrics.MemoryHits)
	fmt.Printf("Memory Misses:           %d\n", a.metrics.MemoryMisses)
	fmt.Printf("Error Count:             %d\n", a.metrics.ErrorCount)
	fmt.Printf("Uptime:                  %s\n", time.Since(a.startTime).String())
	if !a.metrics.LastQueryTime.IsZero() {
		fmt.Printf("Last Query:              %s ago\n", time.Since(a.metrics.LastQueryTime).String())
	}

	graphMetrics := a.graphEngine.GetMetrics()
	fmt.Printf("\n🧠 Reasoning Graph Metrics:\n")
	fmt.Printf("  Nodes Expanded:          %d\n", graphMetrics.NodesExpanded)
	fmt.Printf("  Nodes Pruned:            %d\n", graphMetrics.NodesPruned)
	fmt.Printf("  Paths Explored:          %d\n", graphMetrics.PathsExplored)
	fmt.Printf("  Avg Node Score:          %.3f\n", graphMetrics.AvgNodeScore)
	fmt.Printf("  Last Expansion Time:     %v\n", graphMetrics.ExpansionTime)
	fmt.Println()
}

func (a *Agent) printFinalStats() {
	fmt.Println("\n" + strings.Repeat("═", 60))
	fmt.Println("   Final Session Statistics")
	fmt.Println(strings.Repeat("═", 60))
	a.printAgentStats()
	fmt.Printf("Memory Store: %s\n", a.memory.Stats())
	fmt.Println(strings.Repeat("═", 60))
}
