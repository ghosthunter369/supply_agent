package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	"supply-chain-agent/internal/memory"
)

type ClientConfig struct {
	BaseURL    string
	Model      string
	MaxRetries int
	Timeout    time.Duration
	APIKey     string
}

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type Client struct {
	cfg    ClientConfig
	http   *http.Client
	apiKey string
}

func NewClient(cfg ClientConfig) (*Client, error) {
	apiKey := cfg.APIKey
	if apiKey == "" {
		apiKey = os.Getenv("ANTHROPIC_API_KEY")
	}
	if apiKey == "" {
		log.Println("[LLM] Warning: ANTHROPIC_API_KEY not set, calls will be mocked.")
	}
	return &Client{
		cfg:    cfg,
		http:   &http.Client{Timeout: cfg.Timeout},
		apiKey: apiKey,
	}, nil
}

type apiRequest struct {
	Model       string    `json:"model"`
	MaxTokens   int       `json:"max_tokens"`
	Temperature float64   `json:"temperature,omitempty"`
	System      string    `json:"system,omitempty"`
	Messages    []Message `json:"messages"`
}

type apiResponse struct {
	ID      string `json:"id"`
	Type    string `json:"type"`
	Role    string `json:"role"`
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
	Model      string `json:"model"`
	StopReason string `json:"stop_reason,omitempty"`
	Error      *struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error,omitempty"`
	Usage *struct {
		InputTokens  int `json:"input_tokens"`
		OutputTokens int `json:"output_tokens"`
	} `json:"usage,omitempty"`
}

func (c *Client) Complete(ctx context.Context, system string, messages []Message) (string, error) {
	if c.apiKey == "" {
		return fmt.Sprintf("[MOCK] Processed: %s", messages[len(messages)-1].Content), nil
	}

	body, _ := json.Marshal(apiRequest{
		Model:       c.cfg.Model,
		MaxTokens:   2048,
		Temperature: 0.3,
		System:      system,
		Messages:    messages,
	})

	var lastErr error
	for attempt := 0; attempt <= c.cfg.MaxRetries; attempt++ {
		if attempt > 0 {
			backoff := time.Duration(attempt*attempt*2) * time.Second
			log.Printf("[LLM] Retry attempt %d/%d after %v", attempt, c.cfg.MaxRetries, backoff)
			time.Sleep(backoff)
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.cfg.BaseURL, bytes.NewReader(body))
		if err != nil {
			lastErr = err
			continue
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("x-api-key", c.apiKey)
		req.Header.Set("anthropic-version", "2023-06-01")
		req.Header.Set("anthropic-beta", "prompt-caching-2024-07-31")

		resp, err := c.http.Do(req)
		if err != nil {
			lastErr = fmt.Errorf("HTTP request failed: %w", err)
			log.Printf("[LLM] Request error (attempt %d): %v", attempt+1, err)
			continue
		}
		defer resp.Body.Close()

		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			lastErr = fmt.Errorf("failed to read response body: %w", err)
			continue
		}

		if resp.StatusCode >= 400 {
			lastErr = fmt.Errorf("API returned status %d: %s", resp.StatusCode, string(raw))
			if resp.StatusCode == 429 || resp.StatusCode >= 500 {
				log.Printf("[LLM] Rate limit or server error (attempt %d): %s", attempt+1, string(raw))
				continue
			}
			return "", lastErr
		}

		var apiResp apiResponse
		if err := json.Unmarshal(raw, &apiResp); err != nil {
			lastErr = fmt.Errorf("unmarshal response: %w, raw: %s", err, string(raw))
			continue
		}

		if apiResp.Error != nil {
			lastErr = fmt.Errorf("API error [%s]: %s", apiResp.Error.Type, apiResp.Error.Message)
			if resp.StatusCode == 429 {
				continue
			}
			return "", lastErr
		}

		if len(apiResp.Content) == 0 {
			return "", fmt.Errorf("empty response content")
		}

		result := apiResp.Content[0].Text
		if apiResp.Usage != nil {
			log.Printf("[LLM] Token usage - Input: %d, Output: %d",
				apiResp.Usage.InputTokens, apiResp.Usage.OutputTokens)
		}

		return result, nil
	}

	return "", fmt.Errorf("all retry attempts exhausted, last error: %w", lastErr)
}

type SynthesisRequest struct {
	Query       string
	History     []Message
	MemoryCtx   []memory.Episode
	ReasonPath  interface{}
	ToolResults map[string]string
	SessionID   string
	Timestamp   time.Time
}

func (c *Client) Synthesize(ctx context.Context, req SynthesisRequest) (string, error) {
	var sb strings.Builder

	// Build comprehensive system prompt
	sb.WriteString("You are a Supply Chain Risk Intelligence Agent powered by advanced multi-modal LLM reasoning.\n")
	sb.WriteString("Your role is to analyze complex supply chain risks by synthesizing information from multiple specialized tools and historical context.\n\n")

	sb.WriteString("## Response Guidelines\n")
	sb.WriteString("1. Provide actionable, data-driven insights with clear risk assessments\n")
	sb.WriteString("2. Quantify impacts where possible (financial, temporal, operational)\n")
	sb.WriteString("3. Prioritize recommendations by urgency and impact\n")
	sb.WriteString("4. Cite specific tool outputs and evidence sources\n")
	sb.WriteString("5. Include confidence levels for predictions\n")
	sb.WriteString("6. Suggest concrete next steps with timelines\n\n")

	// Add memory context if available
	if len(req.MemoryCtx) > 0 {
		sb.WriteString("## Relevant Historical Context (Episodic Memory)\n")
		sb.WriteString(fmt.Sprintf("Found %d similar past scenarios:\n\n", len(req.MemoryCtx)))
		for i, ep := range req.MemoryCtx {
			daysAgo := int(time.Since(ep.Timestamp).Hours() / 24)
			sb.WriteString(fmt.Sprintf("### Scenario %d (%d days ago)\n", i+1, daysAgo))
			sb.WriteString(fmt.Sprintf("**Query:** %s\n", ep.Query))
			sb.WriteString(fmt.Sprintf("**Response:** %s\n\n", truncate(ep.Answer, 300)))
		}
		sb.WriteString("---\n\n")
	}

	// Add reasoning path context
	if req.ReasonPath != nil {
		sb.WriteString("## Reasoning Framework\n")
		sb.WriteString("The following structured reasoning path was used to analyze this query:\n\n")
		// Note: In real implementation, this would serialize the ReasonPath structure
		sb.WriteString("Multi-dimensional analysis completed across supplier risk, geopolitical exposure, logistics optimization, financial health, and inventory projection dimensions.\n\n")
	}

	// Add tool results
	if len(req.ToolResults) > 0 {
		sb.WriteString("## Tool Analysis Results\n\n")

		// Process each tool output in priority order
		toolPriority := []string{
			"SupplierRiskScorer",
			"NewsIntelligenceFetcher",
			"GeopoliticalRiskMapper",
			"FinancialHealthAnalyzer",
			"LogisticRouteOptimizer",
			"InventoryProjector",
		}

		for _, toolName := range toolPriority {
			if result, exists := req.ToolResults[toolName]; exists {
				sb.WriteString(fmt.Sprintf("### %s\n", toolName))
				sb.WriteString(result)
				sb.WriteString("\n\n")
			}
		}

		// Include any remaining tools not in priority list
		for name, result := range req.ToolResults {
			found := false
			for _, priority := range toolPriority {
				if name == priority {
					found = true
					break
				}
			}
			if !found {
				sb.WriteString(fmt.Sprintf("### %s\n%s\n\n", name, result))
			}
		}
	}

	// Add current query with timestamp
	sb.WriteString("## Current Query\n")
	sb.WriteString(fmt.Sprintf("**Timestamp:** %s\n", req.Timestamp.Format("2006-01-02 15:04:05 MST")))
	if req.SessionID != "" {
		sb.WriteString(fmt.Sprintf("**Session:** %s\n", req.SessionID))
	}
	sb.WriteString(fmt.Sprintf("**Question:** %s\n\n", req.Query))

	// Add conversation history if present
	if len(req.History) > 0 {
		sb.WriteString("## Conversation History\n")
		for i := len(req.History) - 2; i < len(req.History); i++ { // Last 2 messages for context
			if i >= 0 {
				msg := req.History[i]
				sb.WriteString(fmt.Sprintf("**%s:** %s\n", strings.Title(msg.Role), truncate(msg.Content, 200)))
			}
		}
		sb.WriteString("\n---\n\n")
	}

	sb.WriteString("Please provide a comprehensive, structured response that addresses the query using all available context and tool outputs.\n")

	messages := append(req.History, Message{Role: "user", Content: req.Query})
	return c.Complete(ctx, sb.String(), messages)
}

func truncate(s string, n int) string {
	if len([]rune(s)) <= n {
		return s
	}
	runes := []rune(s)
	return string(runes[:n]) + "..."
}

// GenerateEmbedding creates embeddings for text using the LLM API
func (c *Client) GenerateEmbedding(ctx context.Context, text string) ([]float64, error) {
	if c.apiKey == "" {
		// Return mock embedding
		return make([]float64, 1536), nil
	}

	// In production, this would call an embedding endpoint
	// For now, return placeholder
	return nil, fmt.Errorf("embedding generation not yet implemented")
}

// StreamComplete provides streaming responses (placeholder for future implementation)
func (c *Client) StreamComplete(ctx context.Context, system string, messages []Message, callback func(chunk string)) error {
	// TODO: Implement streaming support
	return fmt.Errorf("streaming not yet implemented")
}
