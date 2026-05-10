package memory

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// Config holds memory store configuration.
type Config struct {
	Dimensions  int
	MaxCapacity int
	PersistPath string
}

// Episode is a single stored interaction.
type Episode struct {
	SessionID string    `json:"session_id"`
	Query     string    `json:"query"`
	Answer    string    `json:"answer"`
	Embedding []float64 `json:"embedding,omitempty"`
	Timestamp time.Time `json:"timestamp"`
}

// VectorMemoryStore is a lightweight in-process episodic memory with cosine similarity search.
type VectorMemoryStore struct {
	mu       sync.RWMutex
	episodes []Episode
	cfg      Config
}

// NewVectorMemoryStore creates (and optionally loads) a memory store.
func NewVectorMemoryStore(cfg Config) (*VectorMemoryStore, error) {
	s := &VectorMemoryStore{cfg: cfg}
	if cfg.PersistPath != "" {
		if err := os.MkdirAll(filepath.Dir(cfg.PersistPath), 0755); err != nil {
			return nil, err
		}
		_ = s.load(cfg.PersistPath) // best-effort load
	}
	return s, nil
}

// Store saves an episode to memory.
func (s *VectorMemoryStore) Store(ctx context.Context, ep Episode) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	// Synthetic embedding from query tokens (placeholder for real embedding API)
	ep.Embedding = syntheticEmbed(ep.Query, s.cfg.Dimensions)

	if len(s.episodes) >= s.cfg.MaxCapacity {
		// Evict oldest
		s.episodes = s.episodes[1:]
	}
	s.episodes = append(s.episodes, ep)

	if s.cfg.PersistPath != "" {
		_ = s.persist(s.cfg.PersistPath)
	}
	return nil
}

// Retrieve returns the top-k most similar episodes.
func (s *VectorMemoryStore) Retrieve(ctx context.Context, query string, k int) ([]Episode, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if len(s.episodes) == 0 {
		return nil, nil
	}

	qEmbed := syntheticEmbed(query, s.cfg.Dimensions)

	type scored struct {
		ep    Episode
		score float64
	}
	results := make([]scored, len(s.episodes))
	for i, ep := range s.episodes {
		results[i] = scored{ep: ep, score: cosine(qEmbed, ep.Embedding)}
	}
	sort.Slice(results, func(i, j int) bool { return results[i].score > results[j].score })

	if k > len(results) {
		k = len(results)
	}
	out := make([]Episode, k)
	for i := range out {
		out[i] = results[i].ep
	}
	return out, nil
}

// Close persists and releases resources.
func (s *VectorMemoryStore) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cfg.PersistPath != "" {
		return s.persist(s.cfg.PersistPath)
	}
	return nil
}

func (s *VectorMemoryStore) persist(path string) error {
	data, err := json.Marshal(s.episodes)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

func (s *VectorMemoryStore) load(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, &s.episodes)
}

// syntheticEmbed creates a deterministic pseudo-embedding from text tokens.
// In production this would call an embedding API.
func syntheticEmbed(text string, dims int) []float64 {
	tokens := strings.Fields(strings.ToLower(text))
	vec := make([]float64, dims)
	for i, tok := range tokens {
		for j, ch := range tok {
			idx := (i*31 + j*17 + int(ch)) % dims
			vec[idx] += 1.0 / float64(len(tokens)+1)
		}
	}
	return normalize(vec)
}

func normalize(v []float64) []float64 {
	var sum float64
	for _, x := range v {
		sum += x * x
	}
	if sum == 0 {
		return v
	}
	norm := math.Sqrt(sum)
	for i := range v {
		v[i] /= norm
	}
	return v
}

func cosine(a, b []float64) float64 {
	if len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// Len returns the number of stored episodes.
func (s *VectorMemoryStore) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.episodes)
}

// Stats returns a human-readable summary.
func (s *VectorMemoryStore) Stats() string {
	return fmt.Sprintf("VectorMemoryStore{episodes=%d, capacity=%d, dims=%d}",
		s.Len(), s.cfg.MaxCapacity, s.cfg.Dimensions)
}
