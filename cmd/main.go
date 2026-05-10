package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"

	"supply-chain-agent/internal/agent"
	"supply-chain-agent/internal/memory"
)

func main() {
	var (
		configPath = flag.String("config", "configs/config.yaml", "path to config file")
		mode       = flag.String("mode", "interactive", "run mode: interactive | batch | server")
		taskFile   = flag.String("task", "", "batch task file (required in batch mode)")
	)
	flag.Parse()

	fmt.Println(`
  ╔══════════════════════════════════════════════════════╗
  ║    Supply Chain Risk Intelligence Agent v1.0         ║
  ║    Powered by Multi-Modal LLM Reasoning Engine       ║
  ╚══════════════════════════════════════════════════════╝
`)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Handle OS signals
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	go func() {
		<-sigCh
		fmt.Println("\n[Agent] Received shutdown signal, gracefully terminating...")
		cancel()
	}()

	// Initialize vector memory store
	memStore, err := memory.NewVectorMemoryStore(memory.Config{
		Dimensions:  1536,
		MaxCapacity: 50000,
		PersistPath: "./data/memory.db",
	})
	if err != nil {
		log.Fatalf("Failed to initialize memory store: %v", err)
	}
	defer memStore.Close()

	// Initialize agent
	ag, err := agent.New(agent.Config{
		ConfigPath:  *configPath,
		MemoryStore: memStore,
		Mode:        *mode,
	})
	if err != nil {
		log.Fatalf("Failed to initialize agent: %v", err)
	}

	switch *mode {
	case "batch":
		if *taskFile == "" {
			log.Fatal("--task flag is required in batch mode")
		}
		if err := ag.RunBatch(ctx, *taskFile); err != nil {
			log.Fatalf("Batch run failed: %v", err)
		}
	case "server":
		fmt.Println("[Agent] Starting HTTP server on :8080")
		if err := ag.RunServer(ctx, ":8080"); err != nil {
			log.Fatalf("Server failed: %v", err)
		}
	default:
		ag.RunInteractive(ctx)
	}
}
