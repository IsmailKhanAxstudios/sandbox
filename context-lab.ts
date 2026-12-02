import OpenAI from "openai";
import * as dotenv from "dotenv";

dotenv.config();

const deepseek = new OpenAI({
  baseURL: "https://api.deepseek.com",
  apiKey: "sk-4768b56786264b76bda63eeba118ff2f",
});

// ==========================================
// STEP 1: Typed Context Sections
// ==========================================
export interface ContextSection {
  name: string;
  priority: number; // Higher = survives budget cuts first
  maxTokens: number; // Personal cap for this section
  content: string;
}

export interface SectionLog {
  name: string;
  originalTokens: number;
  finalTokens: number;
  status: "kept" | "truncated" | "dropped";
}

export interface BuildResult {
  sections: ContextSection[];
  logs: SectionLog[];
  totalTokens: number;
}

// ==========================================
// STEP 2 & 3: Token Estimator & Budget Allocator
// ==========================================
export class ContextBuilder {
  static estimateTokens(text: string): number {
    if (!text) return 0;
    return Math.ceil(text.length / 4);
  }

  static truncateToTokens(text: string, maxTokens: number): string {
    const maxChars = maxTokens * 4;
    if (text.length <= maxChars) return text;
    return text.slice(0, maxChars) + "...[truncated]";
  }

  static build(sections: ContextSection[], totalBudget: number): BuildResult {
    let remainingBudget = totalBudget;
    const logs: SectionLog[] = [];

    // 1. Tag original order (keeps static prefix at top for DeepSeek caching)
    const indexed = sections.map((sec, index) => ({
      ...sec,
      originalIndex: index,
    }));

    // 2. Sort by priority descending (VIPs claim budget first)
    const byPriority = [...indexed].sort((a, b) => b.priority - a.priority);
    const surviving: (ContextSection & { originalIndex: number })[] = [];

    for (const sec of byPriority) {
      const originalTokens = this.estimateTokens(sec.content);
      if (originalTokens === 0) continue;

      const allowedTokens = Math.min(sec.maxTokens, remainingBudget);

      if (allowedTokens <= 10) {
        logs.push({
          name: sec.name,
          originalTokens,
          finalTokens: 0,
          status: "dropped",
        });
      } else if (originalTokens <= allowedTokens) {
        surviving.push(sec);
        remainingBudget -= originalTokens;
        logs.push({
          name: sec.name,
          originalTokens,
          finalTokens: originalTokens,
          status: "kept",
        });
      } else {
        const trimmed = this.truncateToTokens(sec.content, allowedTokens);
        const finalTokens = this.estimateTokens(trimmed);
        surviving.push({ ...sec, content: trimmed });
        remainingBudget -= finalTokens;
        logs.push({
          name: sec.name,
          originalTokens,
          finalTokens,
          status: "truncated",
        });
      }
    }

    // 3. Restore original cache-friendly order
    const ordered = surviving
      .sort((a, b) => a.originalIndex - b.originalIndex)
      .map(({ originalIndex, ...rest }) => rest);

    const totalTokens = ordered.reduce(
      (sum, s) => sum + this.estimateTokens(s.content),
      0,
    );

    return { sections: ordered, logs, totalTokens };
  }
}

// ==========================================
// STEP 4: Sliding Window + Rolling Summary
// ==========================================
interface ChatTurn {
  user: string;
  assistant: string;
}

class ConversationMemory {
  private windowSize = 4; // Keep last 4 turns verbatim
  private recentTurns: ChatTurn[] = [];
  private rollingSummary = "";

  getSummary(): string {
    return this.rollingSummary;
  }

  getFormattedHistory(): string {
    return this.recentTurns
      .map((t) => `User: ${t.user}\nAssistant: ${t.assistant}`)
      .join("\n\n");
  }

  async addTurn(user: string, assistant: string): Promise<void> {
    this.recentTurns.push({ user, assistant });

    if (this.recentTurns.length > this.windowSize) {
      const oldest = this.recentTurns.shift()!;
      this.rollingSummary = await this.compressSummary(
        this.rollingSummary,
        oldest,
      );
    }
  }

  private async compressSummary(
    oldSummary: string,
    evictedTurn: ChatTurn,
  ): Promise<string> {
    const prompt = `Update this concise summary with the new exchange. Keep key facts/names/numbers in under 60 words.
Existing summary: ${oldSummary || "None"}
New exchange:
User: ${evictedTurn.user}
Assistant: ${evictedTurn.assistant}`;

    const res = await deepseek.chat.completions.create({
      model: "deepseek-chat",
      messages: [{ role: "user", content: prompt }],
      max_tokens: 100,
    });

    return res.choices[0]?.message?.content?.trim() || oldSummary;
  }
}

// ==========================================
// STEP 5 & 6: 20-Turn Simulation + Stress Test
// ==========================================
async function runSimulation() {
  const memory = new ConversationMemory();
  const TOTAL_BUDGET = 1200;

  // 100% static prefix so DeepSeek caches it across every single turn
  const staticSystemPrompt =
    "You are a concise backend engineering mentor. Always reply in 1-2 short sentences. " +
    "Follow clean architecture principles, validate inputs strictly, and avoid unnecessary dependencies. ".repeat(
      15,
    );

  const staticUserProfile =
    "User: Ali | Location: Khobar | Stack: Node.js, TypeScript, Postgres | Goal: Production AI backend.";

  const scriptedQueries = [
    "Hi, my name is Ali and I am building a chat backend in Khobar.",
    "What database should I use to store chat history?",
    "Why is PostgreSQL good for JSON and relational data?",
    "Should I use SSE or WebSockets for streaming tokens?",
    "How do I prevent users from spamming my /chat endpoint?",
    "What validation library works best with Express and TypeScript?",
    "Remind me what my name and city are?",
    "How does prompt caching save money on DeepSeek?",
    "Why should static prompts go at the top of the payload?",
    "What happens if a user pastes a 50-page PDF?",
    "How do I estimate tokens quickly without a heavy library?",
    "When should I upgrade from chars/4 to tiktoken?",
    "What is the risk of storing unredacted PII in summaries?",
    "How should I handle a client closing the browser mid-stream?",
    "Summarize the huge document attached below for me.", // TURN 15: Stress test!
    "Did that huge document crash our token budget?",
    "Why did you drop the low-priority document?",
    "What stack did I tell you I am using earlier?",
    "Give me one tip for logging token usage in Postgres.",
    "Wrap up everything we covered in one sentence.",
  ];

  const reportTable: any[] = [];

  console.log("🚀 Starting 20-Turn DeepSeek ContextBuilder Simulation...\n");

  for (let i = 0; i < scriptedQueries.length; i++) {
    const turnNum = i + 1;
    const query = scriptedQueries[i];

    // Turn 15 injects a massive ~8,000-token irrelevant document
    const retrievedChunk =
      turnNum === 15
        ? "IRRELEVANT MASSIVE LOG DUMP: Error 404 on legacy server node-8821. ".repeat(
            800,
          )
        : turnNum % 3 === 0
          ? "Doc snippet: Always index user_id and created_at on your Postgres messages table."
          : "";

    const rawSections: ContextSection[] = [
      {
        name: "system",
        priority: 100,
        maxTokens: 450,
        content: staticSystemPrompt,
      },
      {
        name: "profile",
        priority: 90,
        maxTokens: 100,
        content: staticUserProfile,
      },
      {
        name: "summary",
        priority: 75,
        maxTokens: 200,
        content: memory.getSummary(),
      },
      {
        name: "history",
        priority: 80,
        maxTokens: 350,
        content: memory.getFormattedHistory(),
      },
      {
        name: "retrieved",
        priority: 20,
        maxTokens: 300,
        content: retrievedChunk,
      },
      { name: "user_query", priority: 100, maxTokens: 150, content: query },
    ];

    const built = ContextBuilder.build(rawSections, TOTAL_BUDGET);

    // Keep system message 100% static (system + profile) for maximum cache hits
    const topSystem = built.sections
      .filter((s) => ["system", "profile"].includes(s.name))
      .map((s) => `[${s.name.toUpperCase()}]\n${s.content}`)
      .join("\n\n");

    // Dynamic context goes in user message below the cached prefix
    const bottomUser = built.sections
      .filter((s) =>
        ["summary", "history", "retrieved", "user_query"].includes(s.name),
      )
      .map((s) => `[${s.name.toUpperCase()}]\n${s.content}`)
      .join("\n\n");

    const response = await deepseek.chat.completions.create({
      model: "deepseek-chat",
      messages: [
        { role: "system", content: topSystem },
        { role: "user", content: bottomUser },
      ],
      max_tokens: 120,
    });

    const reply = response.choices[0]?.message?.content?.trim() || "";
    const usage: any = response.usage || {};

    const droppedOrCut =
      built.logs
        .filter((l) => l.status !== "kept")
        .map((l) => `${l.name}(${l.status})`)
        .join(", ") || "none";

    reportTable.push({
      Turn: turnNum,
      EstTokens: built.totalTokens,
      ActualPromptTokens: usage.prompt_tokens ?? 0,
      CacheHitTokens: usage.prompt_cache_hit_tokens ?? 0,
      CacheMissTokens: usage.prompt_cache_miss_tokens ?? 0,
      BudgetActions: droppedOrCut,
    });

    console.log(`Turn ${turnNum}: "${query}"`);
    console.log(`   -> DeepSeek: "${reply}"\n`);

    await memory.addTurn(query, reply);
  }

  console.log("\n📊 20-TURN TOKEN & CACHE REPORT:");
  console.table(reportTable);
}

runSimulation().catch(console.error);
