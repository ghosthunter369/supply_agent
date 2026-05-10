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
		apiKey     = flag.String("api-key", "", "Anthropic API key (overrides env var)")
		logLevel   = flag.String("log-level", "info", "log level: debug | info | warn | error")
	)
	flag.Parse()

	// Set up logging
	setupLogging(*logLevel)

	// Display banner
	displayBanner()

	// Create context with cancellation
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Handle OS signals for graceful shutdown
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	go func() {
		sig := <-sigCh
		fmt.Printf("\n\n[Agent] Received signal: %v\n", sig)
		fmt.Println("[Agent] Initiating graceful shutdown...")
		cancel()
	}()

	// Initialize vector memory store
	fmt.Println("\n📦 Initializing Memory Store...")
	memStore, err := memory.NewVectorMemoryStore(memory.Config{
		Dimensions:  1536,
		MaxCapacity: 50000,
		PersistPath: "./data/memory.db",
		EnableIndex: true,
	})
	if err != nil {
		log.Fatalf("❌ Failed to initialize memory store: %v", err)
	}
	defer func() {
		fmt.Println("\n💾 Closing memory store...")
		if err := memStore.Close(); err != nil {
			log.Printf("Warning: Error closing memory store: %v", err)
		}
	}()
	fmt.Printf("✅ Memory store initialized: %s\n", memStore.Stats())

	// Set API key if provided
	if *apiKey != "" {
		os.Setenv("ANTHROPIC_API_KEY", *apiKey)
	}

	// Initialize agent
	fmt.Println("\n🤖 Initializing Agent...")
	ag, err := agent.New(agent.Config{
		ConfigPath:  *configPath,
		MemoryStore: memStore,
		Mode:        *mode,
	})
	if err != nil {
		log.Fatalf("❌ Failed to initialize agent: %v", err)
	}
	fmt.Println("✅ Agent initialized successfully\n")

	// Run in specified mode
	switch *mode {
	case "batch":
		if *taskFile == "" {
			log.Fatal("❌ --task flag is required in batch mode")
		}
		fmt.Println("📋 Starting batch processing mode...")
		if err := ag.RunBatch(ctx, *taskFile); err != nil {
			log.Fatalf("❌ Batch run failed: %v", err)
		}
		fmt.Println("\n✅ Batch processing completed")

	case "server":
		fmt.Println("🌐 Starting HTTP server mode...")
		if err := ag.RunServer(ctx, ":8080"); err != nil {
			log.Fatalf("❌ Server failed: %v", err)
		}

	default: // interactive mode
		fmt.Println("💬 Starting interactive mode...\n")
		ag.RunInteractive(ctx)
	}
}

// setupLogging configures the logging level
func setupLogging(level string) {
	switch level {
	case "debug":
		log.SetFlags(log.LstdFlags | log.Lmicroseconds)
	case "info":
		log.SetFlags(log.LstdFlags)
	case "warn", "error":
		log.SetFlags(log.LstdFlags)
	default:
		log.SetFlags(log.LstdFlags)
	}
}

// displayBanner shows the application banner
func displayBanner() {
	fmt.Println(`
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║     ███████╗██╗   ██╗███████╗ ██████╗                       ║
║     ██╔════╝██║   ██║██╔════╝██╔═══██╗                      ║
║     ███████╗██║   ██║███████╗██║   ██║                      ║
║     ╚════██║██║   ██║╚════██║██║   ██║                      ║
║     ███████║╚██████╔╝███████║╚██████╔╝                      ║
║     ╚══════╝ ╚═════╝ ╚══════╝ ╚═════╝                       ║
║                                                              ║
║          Supply Chain Risk Intelligence Agent                ║
║              Powered by Advanced AI Reasoning                ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝`)

	fmt.Println("\nVersion: 1.0.0")
	fmt.Println("Build: 2026-05-10")
	fmt.Println("License: Enterprise Edition")
}
