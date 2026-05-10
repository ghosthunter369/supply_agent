package memory

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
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
	EnableIndex bool
}

// Episode is a single stored interaction with rich metadata.
type Episode struct {
	ID           string                 `json:"id"`
	SessionID    string                 `json:"session_id"`
	Query        string                 `json:"query"`
	Answer       string                 `json:"answer"`
	Embedding    []float64              `json:"embedding,omitempty"`
	Timestamp    time.Time              `json:"timestamp"`
	Metadata     map[string]interface{} `json:"metadata,omitempty"`
	Tags         []string               `json:"tags,omitempty"`
	RiskScore    float64                `json:"risk_score,omitempty"`
	ToolsUsed    []string               `json:"tools_used,omitempty"`
	Duration     time.Duration          `json:"duration,omitempty"`
	UserFeedback int                    `json:"user_feedback,omitempty"` // -1 negative, 0 neutral, 1 positive
}

// VectorMemoryStore is a lightweight in-process episodic memory with cosine similarity search.
type VectorMemoryStore struct {
	mu       sync.RWMutex
	episodes []Episode
	cfg      Config
	index    *MemoryIndex
	stats    StoreStats
}

// MemoryIndex provides fast retrieval capabilities.
type MemoryIndex struct {
	tagIndex     map[string][]int // tag -> episode indices
	sessionIndex map[string][]int // session_id -> episode indices
	timeBuckets  map[string][]int // date bucket -> episode indices
}

// StoreStats tracks memory store performance.
type StoreStats struct {
	TotalStores     int
	TotalRetrievals int
	AvgSimilarity   float64
	CacheHits       int
	CacheMisses     int
	LastCompaction  time.Time
}

// NewVectorMemoryStore creates (and optionally loads) a memory store.
func NewVectorMemoryStore(cfg Config) (*VectorMemoryStore, error) {
	s := &VectorMemoryStore{
		cfg: cfg,
		index: &MemoryIndex{
			tagIndex:     make(map[string][]int),
			sessionIndex: make(map[string][]int),
			timeBuckets:  make(map[string][]int),
		},
	}

	if cfg.PersistPath != "" {
		if err := os.MkdirAll(filepath.Dir(cfg.PersistPath), 0755); err != nil {
			return nil, fmt.Errorf("creating persist directory: %w", err)
		}
		if err := s.load(cfg.PersistPath); err != nil {
			log.Printf("[Memory] Warning: Failed to load existing memory: %v", err)
		} else {
			log.Printf("[Memory] Loaded %d episodes from %s", len(s.episodes), cfg.PersistPath)
		}
	}

	return s, nil
}

// Store saves an episode to memory with automatic indexing.
func (s *VectorMemoryStore) Store(ctx context.Context, ep Episode) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	// Generate ID if not present
	if ep.ID == "" {
		ep.ID = fmt.Sprintf("ep-%d-%d", time.Now().UnixNano(), len(s.episodes))
	}

	// Ensure timestamp
	if ep.Timestamp.IsZero() {
		ep.Timestamp = time.Now()
	}

	// Initialize metadata if needed
	if ep.Metadata == nil {
		ep.Metadata = make(map[string]interface{})
	}

	// Generate embedding from query (placeholder for real embedding API)
	if len(ep.Embedding) == 0 {
		ep.Embedding = generateEmbedding(ep.Query, s.cfg.Dimensions)
	}

	// Extract tags from query and tools used
	if len(ep.Tags) == 0 {
		ep.Tags = extractTags(ep.Query, ep.ToolsUsed)
	}

	// Eviction policy: remove oldest if at capacity
	if len(s.episodes) >= s.cfg.MaxCapacity {
		log.Printf("[Memory] Capacity reached (%d), evicting oldest episode", s.cfg.MaxCapacity)
		s.episodes = s.episodes[1:]
		s.rebuildIndex()
	}

	// Add to store
	idx := len(s.episodes)
	s.episodes = append(s.episodes, ep)

	// Update indexes
	s.indexEpisode(idx, ep)

	// Update stats
	s.stats.TotalStores++

	// Persist asynchronously
	if s.cfg.PersistPath != "" {
		go func() {
			if err := s.persist(s.cfg.PersistPath); err != nil {
				log.Printf("[Memory] Persist error: %v", err)
			}
		}()
	}

	log.Printf("[Memory] Stored episode %s (total: %d)", ep.ID, len(s.episodes))
	return nil
}

// Retrieve returns the top-k most similar episodes with optional filtering.
func (s *VectorMemoryStore) Retrieve(ctx context.Context, query string, k int) ([]Episode, error) {
	return s.RetrieveWithFilter(ctx, query, k, nil)
}

// RetrieveWithFilter returns top-k episodes with tag/session filters.
func (s *VectorMemoryStore) RetrieveWithFilter(ctx context.Context, query string, k int, filter *RetrievalFilter) ([]Episode, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	s.stats.TotalRetrievals++

	if len(s.episodes) == 0 {
		return nil, nil
	}

	startTime := time.Now()

	// Generate query embedding
	qEmbed := generateEmbedding(query, s.cfg.Dimensions)

	// Candidate selection with optional filtering
	var candidates []int
	if filter != nil && (len(filter.Tags) > 0 || filter.SessionID != "") {
		candidates = s.filterCandidates(filter)
	} else {
		// Use all episodes
		candidates = make([]int, len(s.episodes))
		for i := range candidates {
			candidates[i] = i
		}
	}

	// Score candidates
	type scored struct {
		ep    Episode
		score float64
		idx   int
	}

	results := make([]scored, 0, len(candidates))
	for _, idx := range candidates {
		ep := s.episodes[idx]
		score := cosineSimilarity(qEmbed, ep.Embedding)

		// Boost recent episodes
		recencyBoost := recencyFactor(ep.Timestamp)
		score *= (1.0 + recencyBoost*0.2)

		// Boost high-quality episodes (positive feedback)
		if ep.UserFeedback > 0 {
			score *= 1.1
		}

		results = append(results, scored{ep: ep, score: score, idx: idx})
	}

	// Sort by score descending
	sort.Slice(results, func(i, j int) bool {
		return results[i].score > results[j].score
	})

	// Take top-k
	if k > len(results) {
		k = len(results)
	}

	out := make([]Episode, k)
	var totalScore float64
	for i := range out {
		out[i] = results[i].ep
		totalScore += results[i].score
	}

	// Update stats
	if k > 0 {
		s.stats.AvgSimilarity = (s.stats.AvgSimilarity*float64(s.stats.TotalRetrievals-1) + totalScore/float64(k)) / float64(s.stats.TotalRetrievals)
	}

	log.Printf("[Memory] Retrieved %d episodes in %v (avg similarity: %.3f)",
		k, time.Since(startTime), totalScore/float64(k))

	return out, nil
}

// RetrievalFilter allows filtering during retrieval.
type RetrievalFilter struct {
	Tags      []string
	SessionID string
	MinDate   time.Time
	MaxDate   time.Time
	MinScore  float64
}

// SearchByTag retrieves episodes by tag.
func (s *VectorMemoryStore) SearchByTag(tag string, limit int) ([]Episode, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	indices, ok := s.index.tagIndex[tag]
	if !ok {
		return nil, nil
	}

	result := make([]Episode, 0, len(indices))
	for _, idx := range indices {
		if idx < len(s.episodes) {
			result = append(result, s.episodes[idx])
		}
		if len(result) >= limit {
			break
		}
	}

	return result, nil
}

// SearchBySession retrieves all episodes for a session.
func (s *VectorMemoryStore) SearchBySession(sessionID string) ([]Episode, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	indices, ok := s.index.sessionIndex[sessionID]
	if !ok {
		return nil, nil
	}

	result := make([]Episode, 0, len(indices))
	for _, idx := range indices {
		if idx < len(s.episodes) {
			result = append(result, s.episodes[idx])
		}
	}

	return result, nil
}

// GetStats returns current store statistics.
func (s *VectorMemoryStore) GetStats() StoreStats {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.stats
}

// Len returns the number of stored episodes.
func (s *VectorMemoryStore) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.episodes)
}

// Clear removes all episodes.
func (s *VectorMemoryStore) Clear() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.episodes = nil
	s.index = &MemoryIndex{
		tagIndex:     make(map[string][]int),
		sessionIndex: make(map[string][]int),
		timeBuckets:  make(map[string][]int),
	}

	if s.cfg.PersistPath != "" {
		return os.Remove(s.cfg.PersistPath)
	}

	return nil
}

// Close persists and releases resources.
func (s *VectorMemoryStore) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	log.Printf("[Memory] Closing store, persisting %d episodes", len(s.episodes))

	if s.cfg.PersistPath != "" {
		return s.persist(s.cfg.PersistPath)
	}
	return nil
}

// Compact performs garbage collection and optimizes storage.
func (s *VectorMemoryStore) Compact() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	log.Printf("[Memory] Starting compaction...")

	// Remove low-quality episodes (negative feedback, old)
	cutoff := time.Now().AddDate(-1, 0, 0) // 1 year ago
	var kept []Episode

	for _, ep := range s.episodes {
		// Keep if: recent, or has positive feedback, or no negative feedback
		shouldKeep := ep.Timestamp.After(cutoff) || ep.UserFeedback >= 0
		if shouldKeep {
			kept = append(kept, ep)
		}
	}

	removed := len(s.episodes) - len(kept)
	s.episodes = kept
	s.rebuildIndex()

	s.stats.LastCompaction = time.Now()

	log.Printf("[Memory] Compaction complete: removed %d episodes, kept %d", removed, len(kept))
	return nil
}

// Export exports all episodes to JSON.
func (s *VectorMemoryStore) Export(path string) error {
	s.mu.RLock()
	defer s.mu.RUnlock()

	data, err := json.MarshalIndent(s.episodes, "", "  ")
	if err != nil {
		return fmt.Errorf("marshaling episodes: %w", err)
	}

	return os.WriteFile(path, data, 0644)
}

// Import imports episodes from JSON file.
func (s *VectorMemoryStore) Import(path string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("reading import file: %w", err)
	}

	var episodes []Episode
	if err := json.Unmarshal(data, &episodes); err != nil {
		return fmt.Errorf("unmarshaling episodes: %w", err)
	}

	s.episodes = append(s.episodes, episodes...)
	s.rebuildIndex()

	log.Printf("[Memory] Imported %d episodes from %s", len(episodes), path)
	return nil
}

// Private methods

func (s *VectorMemoryStore) indexEpisode(idx int, ep Episode) {
	// Tag index
	for _, tag := range ep.Tags {
		s.index.tagIndex[tag] = append(s.index.tagIndex[tag], idx)
	}

	// Session index
	s.index.sessionIndex[ep.SessionID] = append(s.index.sessionIndex[ep.SessionID], idx)

	// Time bucket index (by date)
	dateBucket := ep.Timestamp.Format("2006-01")
	s.index.timeBuckets[dateBucket] = append(s.index.timeBuckets[dateBucket], idx)
}

func (s *VectorMemoryStore) rebuildIndex() {
	s.index = &MemoryIndex{
		tagIndex:     make(map[string][]int),
		sessionIndex: make(map[string][]int),
		timeBuckets:  make(map[string][]int),
	}

	for i, ep := range s.episodes {
		s.indexEpisode(i, ep)
	}
}

func (s *VectorMemoryStore) filterCandidates(filter *RetrievalFilter) []int {
	candidateSet := make(map[int]bool)

	// Filter by tags
	if len(filter.Tags) > 0 {
		for _, tag := range filter.Tags {
			if indices, ok := s.index.tagIndex[tag]; ok {
				for _, idx := range indices {
					candidateSet[idx] = true
				}
			}
		}
	}

	// Filter by session
	if filter.SessionID != "" {
		if indices, ok := s.index.sessionIndex[filter.SessionID]; ok {
			for _, idx := range indices {
				candidateSet[idx] = true
			}
		}
	}

	// Convert to slice
	result := make([]int, 0, len(candidateSet))
	for idx := range candidateSet {
		result = append(result, idx)
	}

	return result
}

func (s *VectorMemoryStore) persist(path string) error {
	data, err := json.Marshal(s.episodes)
	if err != nil {
		return fmt.Errorf("marshaling episodes: %w", err)
	}

	tmpPath := path + ".tmp"
	if err := os.WriteFile(tmpPath, data, 0644); err != nil {
		return fmt.Errorf("writing temp file: %w", err)
	}

	if err := os.Rename(tmpPath, path); err != nil {
		return fmt.Errorf("renaming temp file: %w", err)
	}

	return nil
}

func (s *VectorMemoryStore) load(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil // File doesn't exist yet, that's ok
		}
		return fmt.Errorf("reading persist file: %w", err)
	}

	if err := json.Unmarshal(data, &s.episodes); err != nil {
		return fmt.Errorf("unmarshaling episodes: %w", err)
	}

	// Rebuild index
	s.rebuildIndex()

	return nil
}

// Stats returns a human-readable summary.
func (s *VectorMemoryStore) Stats() string {
	s.mu.RLock()
	defer s.mu.RUnlock()

	return fmt.Sprintf("VectorMemoryStore{episodes=%d, capacity=%d, dims=%d, stores=%d, retrievals=%d}",
		len(s.episodes), s.cfg.MaxCapacity, s.cfg.Dimensions,
		s.stats.TotalStores, s.stats.TotalRetrievals)
}

// Helper functions

// generateEmbedding creates a deterministic pseudo-embedding from text tokens.
// In production this would call an embedding API like OpenAI or Cohere.
func generateEmbedding(text string, dims int) []float64 {
	tokens := strings.Fields(strings.ToLower(text))
	vec := make([]float64, dims)

	// Simple hash-based embedding
	for i, tok := range tokens {
		for j, ch := range tok {
			idx := (i*31 + j*17 + int(ch)*13) % dims
			vec[idx] += 1.0 / float64(len(tokens)+1)
		}
	}

	return normalize(vec)
}

// extractTags extracts relevant tags from query and tool usage.
func extractTags(query string, toolsUsed []string) []string {
	var tags []string
	queryLower := strings.ToLower(query)

	// Domain tags
	if strings.Contains(queryLower, "supplier") || strings.Contains(queryLower, "vendor") {
		tags = append(tags, "supplier_risk")
	}
	if strings.Contains(queryLower, "inventory") || strings.Contains(queryLower, "stock") {
		tags = append(tags, "inventory")
	}
	if strings.Contains(queryLower, "logistics") || strings.Contains(queryLower, "shipping") {
		tags = append(tags, "logistics")
	}
	if strings.Contains(queryLower, "financial") || strings.Contains(queryLower, "bankrupt") {
		tags = append(tags, "financial")
	}
	if strings.Contains(queryLower, "geopolitical") || strings.Contains(queryLower, "trade") {
		tags = append(tags, "geopolitical")
	}

	// Tool tags
	for _, tool := range toolsUsed {
		tags = append(tags, "tool:"+tool)
	}

	if len(tags) == 0 {
		tags = append(tags, "general")
	}

	return tags
}

// normalize normalizes a vector to unit length.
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

// cosineSimilarity computes cosine similarity between two vectors.
func cosineSimilarity(a, b []float64) float64 {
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

// recencyFactor calculates a boost factor based on how recent an episode is.
func recencyFactor(timestamp time.Time) float64 {
	hoursSince := time.Since(timestamp).Hours()

	// Exponential decay: recent episodes get higher boost
	// 1 day old: 0.8, 1 week old: 0.3, 1 month old: 0.05
	return math.Exp(-hoursSince / 168.0) // half-life of ~1 week
}
