package agent

import (
	"bufio"
	"context"
	"fmt"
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
}

// Agent is the central orchestrator implementing a ReAct + ToT hybrid loop
// with persistent episodic memory and multi-tool planning.
type Agent struct {
	cfg         Config
	llmClient   *llm.Client
	toolRegistry *tools.Registry
	graphEngine *graph.ReasoningGraph
	memory      *memory.VectorMemoryStore
	sessionID   string
}

// New creates and wires up a new Agent instance.
func New(cfg Config) (*Agent, error) {
	llmClient, err := llm.NewClient(llm.ClientConfig{
		BaseURL:    "https://api.anthropic.com/v1/messages",
		Model:      "claude-sonnet-4-20250514",
		MaxRetries: 3,
		Timeout:    90 * time.Second,
	})
	if err != nil {
		return nil, fmt.Errorf("llm client init: %w", err)
	}

	registry := tools.NewRegistry()
	registry.Register(tools.NewSupplierRiskScorer())
	registry.Register(tools.NewNewsIntelligenceFetcher())
	registry.Register(tools.NewLogisticRouteOptimizer())
	registry.Register(tools.NewFinancialHealthAnalyzer())
	registry.Register(tools.NewGeopoliticalRiskMapper())
	registry.Register(tools.NewInventoryProjector())

	graphEngine := graph.NewReasoningGraph(graph.Config{
		MaxDepth:      8,
		BeamWidth:     4,
		PruneThreshold: 0.25,
	})

	return &Agent{
		cfg:          cfg,
		llmClient:    llmClient,
		toolRegistry: registry,
		graphEngine:  graphEngine,
		memory:       cfg.MemoryStore,
		sessionID:    fmt.Sprintf("session-%d", time.Now().UnixNano()),
	}, nil
}

// RunInteractive runs a REPL-style interactive session.
func (a *Agent) RunInteractive(ctx context.Context) {
	fmt.Println("[Agent] Interactive mode started. Type 'exit' to quit.\n")
	scanner := bufio.NewScanner(os.Stdin)

	var history []llm.Message

	for {
		fmt.Print("You: ")
		if !scanner.Scan() {
			break
		}
		input := strings.TrimSpace(scanner.Text())
		if input == "" {
			continue
		}
		if input == "exit" || input == "quit" {
			fmt.Println("[Agent] Goodbye.")
			break
		}

		response, err := a.processQuery(ctx, input, history)
		if err != nil {
			fmt.Printf("[Agent Error] %v\n\n", err)
			continue
		}

		history = append(history,
			llm.Message{Role: "user", Content: input},
			llm.Message{Role: "assistant", Content: response},
		)

		fmt.Printf("\nAgent: %s\n\n", response)
	}
}

// RunBatch processes a file of newline-separated tasks.
func (a *Agent) RunBatch(ctx context.Context, taskFile string) error {
	data, err := os.ReadFile(taskFile)
	if err != nil {
		return fmt.Errorf("reading task file: %w", err)
	}

	tasks := strings.Split(strings.TrimSpace(string(data)), "\n")
	fmt.Printf("[Agent] Batch mode: processing %d tasks\n\n", len(tasks))

	for i, task := range tasks {
		task = strings.TrimSpace(task)
		if task == "" {
			continue
		}
		fmt.Printf("[Task %d/%d] %s\n", i+1, len(tasks), task)
		result, err := a.processQuery(ctx, task, nil)
		if err != nil {
			fmt.Printf("  ERROR: %v\n\n", err)
			continue
		}
		fmt.Printf("  RESULT: %s\n\n", result)
	}
	return nil
}

// RunServer starts an HTTP server exposing the agent as an API.
func (a *Agent) RunServer(ctx context.Context, addr string) error {
	mux := http.NewServeMux()
	mux.HandleFunc("/query", a.handleHTTPQuery)
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		fmt.Fprintln(w, `{"status":"ok"}`)
	})

	srv := &http.Server{Addr: addr, Handler: mux}
	go func() {
		<-ctx.Done()
		_ = srv.Shutdown(context.Background())
	}()
	return srv.ListenAndServe()
}

func (a *Agent) handleHTTPQuery(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	query := r.FormValue("query")
	if query == "" {
		http.Error(w, "missing query param", http.StatusBadRequest)
		return
	}
	result, err := a.processQuery(r.Context(), query, nil)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	fmt.Fprintf(w, `{"result":%q}`, result)
}

// processQuery is the core ReAct + Tree-of-Thought loop.
func (a *Agent) processQuery(ctx context.Context, query string, history []llm.Message) (string, error) {
	// 1. Retrieve relevant episodic memory
	memCtx, err := a.memory.Retrieve(ctx, query, 5)
	if err != nil {
		memCtx = []memory.Episode{}
	}

	// 2. Build reasoning graph candidates
	thoughts, err := a.graphEngine.Expand(ctx, query, a.llmClient)
	if err != nil {
		return "", fmt.Errorf("graph reasoning: %w", err)
	}

	// 3. Select best reasoning path (beam search over ToT nodes)
	bestPath := a.graphEngine.SelectBestPath(thoughts)

	// 4. Identify and call required tools
	toolResults := make(map[string]string)
	for _, step := range bestPath.Steps {
		if step.RequiresTool {
			tool, ok := a.toolRegistry.Get(step.ToolName)
			if !ok {
				continue
			}
			res, err := tool.Execute(ctx, step.ToolInput)
			if err != nil {
				toolResults[step.ToolName] = fmt.Sprintf("ERROR: %v", err)
			} else {
				toolResults[step.ToolName] = res
			}
		}
	}

	// 5. Synthesize final answer with full context
	answer, err := a.llmClient.Synthesize(ctx, llm.SynthesisRequest{
		Query:       query,
		History:     history,
		MemoryCtx:   memCtx,
		ReasonPath:  bestPath,
		ToolResults: toolResults,
	})
	if err != nil {
		return "", fmt.Errorf("synthesis: %w", err)
	}

	// 6. Store episode for future retrieval
	_ = a.memory.Store(ctx, memory.Episode{
		SessionID: a.sessionID,
		Query:     query,
		Answer:    answer,
		Timestamp: time.Now(),
	})

	return answer, nil
}
