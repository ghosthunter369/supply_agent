package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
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
	apiKey := os.Getenv("ANTHROPIC_API_KEY")
	if apiKey == "" {
		fmt.Println("[LLM] Warning: ANTHROPIC_API_KEY not set, calls will be mocked.")
	}
	return &Client{cfg: cfg, http: &http.Client{Timeout: cfg.Timeout}, apiKey: apiKey}, nil
}

type apiRequest struct {
	Model     string    `json:"model"`
	MaxTokens int       `json:"max_tokens"`
	System    string    `json:"system,omitempty"`
	Messages  []Message `json:"messages"`
}

type apiResponse struct {
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

func (c *Client) Complete(ctx context.Context, system string, messages []Message) (string, error) {
	if c.apiKey == "" {
		return fmt.Sprintf("[MOCK] Processed: %s", messages[len(messages)-1].Content), nil
	}
	body, _ := json.Marshal(apiRequest{Model: c.cfg.Model, MaxTokens: 2048, System: system, Messages: messages})
	var lastErr error
	for attempt := 0; attempt <= c.cfg.MaxRetries; attempt++ {
		if attempt > 0 {
			time.Sleep(time.Duration(attempt*2) * time.Second)
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.cfg.BaseURL, bytes.NewReader(body))
		if err != nil {
			return "", err
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("x-api-key", c.apiKey)
		req.Header.Set("anthropic-version", "2023-06-01")
		resp, err := c.http.Do(req)
		if err != nil {
			lastErr = err
			continue
		}
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		var apiResp apiResponse
		if err := json.Unmarshal(raw, &apiResp); err != nil {
			lastErr = fmt.Errorf("unmarshal: %w", err)
			continue
		}
		if apiResp.Error != nil {
			lastErr = fmt.Errorf("api error: %s", apiResp.Error.Message)
			if resp.StatusCode == 429 {
				continue
			}
			return "", lastErr
		}
		if len(apiResp.Content) == 0 {
			return "", fmt.Errorf("empty response")
		}
		return apiResp.Content[0].Text, nil
	}
	return "", lastErr
}

type SynthesisRequest struct {
	Query       string
	History     []Message
	MemoryCtx   []memory.Episode
	ReasonPath  interface{}
	ToolResults map[string]string
}

func (c *Client) Synthesize(ctx context.Context, req SynthesisRequest) (string, error) {
	var sb strings.Builder
	sb.WriteString("You are a supply chain risk intelligence agent. Use the provided tool outputs and reasoning context to give a precise, actionable answer.\n\n")
	if len(req.MemoryCtx) > 0 {
		sb.WriteString("## Relevant Past Context\n")
		for _, ep := range req.MemoryCtx {
			sb.WriteString(fmt.Sprintf("- [%s] Q: %s -> A: %s\n", ep.Timestamp.Format("2006-01-02"), ep.Query, truncate(ep.Answer, 200)))
		}
	}
	if len(req.ToolResults) > 0 {
		sb.WriteString("\n## Tool Outputs\n")
		for name, result := range req.ToolResults {
			sb.WriteString(fmt.Sprintf("### %s\n%s\n\n", name, result))
		}
	}
	messages := append(req.History, Message{Role: "user", Content: req.Query})
	return c.Complete(ctx, sb.String(), messages)
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
